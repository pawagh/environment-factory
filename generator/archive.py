"""Archive-based generation: MAP-Elites over behavioral descriptors.

The archive is what turns "infinite" into "varied"
(Mouret & Clune 2015; still the standard dedup/coverage machinery in
2025-26 QD systems). A spec earns a place only if it lands in an empty
cell of descriptor space, near-duplicates are structurally impossible
to accumulate.

Filling strategy (zero API cost):
  1. Seed with procedural specs across themes/difficulties.
  2. ACCEL-style: mutate existing elites (variation.py) and keep mutants
     that discover new cells.
Elites also serve as few-shot context for LLM generation (In-context QD,
arXiv 2404.15794), see pipeline.py.

Quality note: classic MAP-Elites keeps the *fittest* spec per cell. For a
training-data factory every validated environment is equally useful, so
this archive is first-valid-in-wins: coverage is the objective and
validity is the bar. That choice is deliberate and documented.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .descriptors import BINS, DESCRIPTOR_NAMES, compute_descriptors
from .procedural import THEMES, generate_procedural
from .spec import EnvironmentSpec
from .validator import validate
from .variation import mutate

TOTAL_CELLS = int(np.prod([len(BINS[n]) + 1 for n in DESCRIPTOR_NAMES]))


@dataclass
class ArchiveEntry:
    spec: EnvironmentSpec
    descriptors: dict[str, float]
    cell: tuple[int, ...]
    solve_ticks: int


@dataclass
class Archive:
    cells: dict[tuple[int, ...], ArchiveEntry] = field(default_factory=dict)
    attempts: int = 0
    accepted: int = 0

    # ------------------------------------------------------------- core ----

    def try_add(self, spec: EnvironmentSpec) -> bool:
        """Validate; insert if the spec discovers an empty cell."""
        self.attempts += 1
        result = validate(spec)
        if not result.ok:
            return False
        desc = compute_descriptors(spec, result.solve_ticks)
        cell = desc.cell()
        if cell in self.cells:
            return False  # near-duplicate: same behavioral niche
        spec.metadata["descriptors"] = desc.as_dict()
        spec.metadata["solve_ticks"] = result.solve_ticks
        self.cells[cell] = ArchiveEntry(spec, desc.as_dict(), cell,
                                        result.solve_ticks)
        self.accepted += 1
        return True

    def coverage(self) -> float:
        return len(self.cells) / TOTAL_CELLS

    def elites(self) -> list[ArchiveEntry]:
        return list(self.cells.values())

    def nearest_elites(self, target: dict[str, float], k: int = 3) -> list[ArchiveEntry]:
        """Elites closest to a descriptor target, few-shot context for the
        LLM pipeline (In-context QD)."""
        def norm_dist(e: ArchiveEntry) -> float:
            d = 0.0
            for name in DESCRIPTOR_NAMES:
                scale = BINS[name][-1] or 1.0
                d += ((e.descriptors[name] - target.get(name, 0.0)) / scale) ** 2
            return d
        return sorted(self.cells.values(), key=norm_dist)[:k]

    # ------------------------------------------------------------- fill ----

    def fill(self, budget: int, seed: int = 0, log=None) -> dict:
        """Spend `budget` generation attempts maximizing coverage. Seeds with
        procedural templates, then mutates random elites (ACCEL-style edits
        discover adjacent cells). Zero API calls."""
        rng = np.random.default_rng(seed)
        seed_share = max(len(THEMES) * 4, budget // 4)

        for i in range(min(seed_share, budget)):
            theme = THEMES[i % len(THEMES)]
            spec = generate_procedural(
                seed=int(rng.integers(1 << 30)), theme=theme,
                difficulty=float(rng.uniform(0.0, 1.0)))
            added = self.try_add(spec)
            if log and added:
                log(f"seed  {spec.name} -> cell {self.cells and len(self.cells)}")

        while self.attempts < budget and self.cells:
            parent = self.elites()[int(rng.integers(len(self.cells)))]
            child = mutate(parent.spec, seed=int(rng.integers(1 << 30)),
                           difficulty_delta=float(rng.choice([-0.15, 0.0, 0.15])))
            added = self.try_add(child)
            if log and added:
                log(f"mut   {child.metadata.get('mutation')} on "
                    f"{parent.spec.name} -> {len(self.cells)} cells")

        return {"attempts": self.attempts, "cells_filled": len(self.cells),
                "coverage": self.coverage()}

    # ------------------------------------------------------- curriculum ----

    def curriculum(self, count: int, curve: str = "linear") -> list[EnvironmentSpec]:
        """Select `count` behaviorally distinct specs, ordered by oracle
        difficulty. Selection is coverage-first (one spec per cell, spread
        across solve-time bins); the curve shapes the ordering while
        sampling stays coverage-first, pure difficulty ramps are the wrong generation target
        (Rutherford et al. 2024), but a difficulty-ordered *presentation*
        of a diverse set is what a curriculum consumer wants."""
        entries = sorted(self.elites(), key=lambda e: e.solve_ticks)
        if not entries:
            return []
        if curve == "flat":
            picks = entries[:count]
        else:  # linear: even spread over the difficulty range
            idx = np.linspace(0, len(entries) - 1, min(count, len(entries)))
            picks = [entries[int(i)] for i in idx]
        return [p.spec for p in picks]

    # ----------------------------------------------------------- persist ----

    def save(self, dirpath: str | Path) -> None:
        dirpath = Path(dirpath)
        dirpath.mkdir(parents=True, exist_ok=True)
        index = []
        for entry in self.cells.values():
            fname = f"{entry.spec.name}.json"
            entry.spec.save(dirpath / fname)
            index.append({"file": fname, "cell": list(entry.cell),
                          "descriptors": entry.descriptors,
                          "solve_ticks": entry.solve_ticks})
        (dirpath / "index.json").write_text(json.dumps(
            {"total_cells": TOTAL_CELLS, "entries": index}, indent=2))

    @classmethod
    def load(cls, dirpath: str | Path) -> "Archive":
        dirpath = Path(dirpath)
        archive = cls()
        index_file = dirpath / "index.json"
        if not index_file.exists():
            return archive
        index = json.loads(index_file.read_text())
        for item in index["entries"]:
            spec = EnvironmentSpec.load(dirpath / item["file"])
            archive.cells[tuple(item["cell"])] = ArchiveEntry(
                spec, item["descriptors"], tuple(item["cell"]),
                item["solve_ticks"])
        return archive


# ------------------------------------------------------------ comparison ----

def random_baseline(budget: int, seed: int = 0) -> dict:
    """Same attempt budget, no archive targeting: random theme/difficulty
    seeds only. The coverage delta vs Archive.fill is the number that shows
    archive-driven generation buys behavioral spread on top of volume."""
    rng = np.random.default_rng(seed)
    seen_cells: set[tuple[int, ...]] = set()
    for _ in range(budget):
        spec = generate_procedural(
            seed=int(rng.integers(1 << 30)),
            theme=str(rng.choice(THEMES)),
            difficulty=float(rng.uniform(0.0, 1.0)))
        result = validate(spec)
        if result.ok:
            seen_cells.add(compute_descriptors(spec, result.solve_ticks).cell())
    return {"attempts": budget, "cells_filled": len(seen_cells),
            "coverage": len(seen_cells) / TOTAL_CELLS}


def plot_coverage(archive: Archive, baseline: dict, out_path: str | Path) -> None:
    """2D projections of the filled archive + the coverage-vs-random bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [("solve_ticks", "threat_density"), ("chain_depth", "hazard_coverage"),
             ("open_ratio", "interactions")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))

    for ax, (nx, ny) in zip(axes[:3], pairs):
        ix, iy = DESCRIPTOR_NAMES.index(nx), DESCRIPTOR_NAMES.index(ny)
        w, h = len(BINS[nx]) + 1, len(BINS[ny]) + 1
        heat = np.zeros((h, w))
        for cell in archive.cells:
            heat[cell[iy], cell[ix]] += 1
        im = ax.imshow(heat, origin="lower", cmap="viridis", aspect="auto")
        ax.set_xlabel(nx)
        ax.set_ylabel(ny)
        ax.set_xticks(range(w))
        ax.set_yticks(range(h))
        fig.colorbar(im, ax=ax, label="specs in cell")

    ax = axes[3]
    ax.bar(["random\nsampling", "archive-\ntargeted"],
           [baseline["cells_filled"], len(archive.cells)],
           color=["#888888", "#2a9d5c"])
    ax.set_ylabel("distinct behavioral cells filled")
    ax.set_title(f"same budget: {baseline['attempts']} attempts")

    fig.suptitle("Behavioral coverage: archive projections and archive-vs-random")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
