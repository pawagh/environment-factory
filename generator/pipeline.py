"""Staged LLM generation pipeline.

    text prompt -> [1 semantic parse] -> [2 layout plan] -> (3 grid realize,
    pure Python) -> [4 entity placement, room-referenced] -> [5 objective
    binding] -> validator (schema + spatial + A* solvability)

Bracketed stages are LLM calls; everything spatial is deterministic code , 
the LLM plans, code renders. On validation failure the errors are fed back
verbatim and the pipeline retries (max 3 attempts), then falls back to the
procedural generator: generation never hard-fails.

Cost controls: specs cache to examples/ keyed by prompt (never regenerate
what's on disk); the system prompt is byte-identical across all stages and
generations and carries a cache_control breakpoint; bulk/curriculum
generation never touches this file (archive.py is zero-API).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.world import COVER, FLOOR, GOAL_ZONE, HAZARD
from . import prompts
from .procedural import (calibrate_time_budgets, generate_procedural,
                         place_on_floor, realize_layout)
from .spec import EnvironmentSpec
from .validator import validate
from .archive import Archive

DEFAULT_MODEL = "claude-sonnet-4-6"   # dev flag: pass model="claude-haiku-4-5"
MAX_ATTEMPTS = 3
FALLBACK_SEED_TRIES = 20


@dataclass
class GenerationReport:
    source: str = "llm"               # "cache" | "llm" | "procedural_fallback"
    attempts: int = 0
    llm_calls: int = 0
    errors: list[list[str]] = field(default_factory=list)


class GenerationPipeline:
    def __init__(self, model: str = DEFAULT_MODEL, client=None,
                 cache_dir: str | Path = "examples", use_cache: bool = True,
                 archive: Archive | None = None):
        self.model = model
        self._client = client            # injectable for tests
        self.cache_dir = Path(cache_dir)
        self.use_cache = use_cache
        self.archive = archive           # optional: elites as few-shot context

    # ------------------------------------------------------------ public ----

    def generate(self, prompt: str, seed: int = 0) -> tuple[EnvironmentSpec, GenerationReport]:
        report = GenerationReport()
        cached = self._load_cached(prompt)
        if cached is not None:
            report.source = "cache"
            return cached, report

        feedback = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            report.attempts = attempt
            try:
                spec = self._run_stages(prompt, seed + attempt - 1, feedback, report)
            except Exception as exc:
                report.errors.append([f"stage failure: {exc}"])
                feedback = prompts.repair_context(attempt, [str(exc)])
                continue
            result = validate(spec)
            if result.ok:
                spec.metadata["source"] = "llm"
                spec.metadata["attempts"] = attempt
                self._save_cached(prompt, spec)
                return spec, report
            report.errors.append(result.errors)
            feedback = prompts.repair_context(attempt, result.errors)

        spec = self._procedural_fallback(prompt, seed)
        report.source = "procedural_fallback"
        self._save_cached(prompt, spec)
        return spec, report

    # ------------------------------------------------------------ stages ----

    def _run_stages(self, prompt: str, seed: int, feedback: str,
                    report: GenerationReport) -> EnvironmentSpec:
        rng = np.random.default_rng(seed)

        semantic = self._ask_json(
            prompts.semantic_parse_prompt(prompt) + feedback, report)

        elite_ctx = ""
        if self.archive is not None and self.archive.cells:
            summaries = [prompts.summarize_spec_for_context(e.spec)
                         for e in list(self.archive.elites())[:2]]
            elite_ctx = prompts.elite_context_block(summaries)
        layout = self._ask_json(
            prompts.layout_prompt(semantic, elite_ctx) + feedback, report)

        grid = realize_layout(layout["rooms"], layout.get("corridors", []),
                              int(layout["width"]), int(layout["height"]))

        placement = self._ask_json(
            prompts.placement_prompt(semantic, layout) + feedback, report)
        entities, grid = _resolve_placements(
            placement["placements"], layout["rooms"], grid, rng)

        entity_ids = [e["id"] for e in entities]
        has_goal = bool((grid == GOAL_ZONE).any())
        objectives = self._ask_json(
            prompts.objective_prompt(semantic, entity_ids, has_goal) + feedback,
            report)["objectives"]

        slug = _slug(prompt)
        spec = EnvironmentSpec(
            name=f"{slug}_{seed}", seed=seed, prompt=prompt,
            grid=grid.tolist(), entities=entities, objectives=objectives,
            metadata={"theme": semantic.get("theme", "custom"),
                      "difficulty": 0.5, "source": "llm"},
        )
        return calibrate_time_budgets(spec)

    def _ask_json(self, user_prompt: str, report: GenerationReport) -> dict:
        report.llm_calls += 1
        response = self._anthropic().messages.create(
            model=self.model,
            max_tokens=2048,
            system=[{"type": "text", "text": prompts.SYSTEM_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        return _extract_json(text)

    def _anthropic(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    # ---------------------------------------------------------- fallback ----

    def _procedural_fallback(self, prompt: str, seed: int) -> EnvironmentSpec:
        """Bounded seed search over the procedural generator. The templates
        validate at ~95% per seed, so 20 tries bounds failure at ~1e-26 , 
        in practice the first or second seed lands."""
        for i in range(FALLBACK_SEED_TRIES):
            spec = generate_procedural(prompt=prompt, seed=seed + i * 977)
            if validate(spec).ok:
                spec.metadata["source"] = "procedural_fallback"
                return spec
        # last resort: known-good fixed template, still validated shape
        spec = generate_procedural(prompt=prompt, seed=1, theme="arena",
                                   difficulty=0.3)
        spec.metadata["source"] = "procedural_fallback"
        return spec

    # ------------------------------------------------------------- cache ----

    def _cache_path(self, prompt: str) -> Path:
        return self.cache_dir / f"{_slug(prompt)}.json"

    def _load_cached(self, prompt: str) -> EnvironmentSpec | None:
        path = self._cache_path(prompt)
        if self.use_cache and path.exists():
            return EnvironmentSpec.load(path)
        return None

    def _save_cached(self, prompt: str, spec: EnvironmentSpec) -> None:
        if self.use_cache:
            spec.save(self._cache_path(prompt))


# ------------------------------------------------------------- resolvers ----

def _resolve_placements(placements: list[dict], rooms: list[dict],
                        grid: np.ndarray, rng: np.random.Generator):
    """Room references -> exact coordinates. Code owns all geometry."""
    grid = grid.copy()
    by_id = {r["id"]: r for r in rooms}
    taken: list[tuple[float, float]] = []
    entities: list[dict] = []

    def room_region(ref) -> tuple[int, int, int, int] | None:
        room = by_id.get(ref)
        if room is None:
            return None
        return (int(room["x"]), int(room["y"]),
                int(room["x"] + room["w"]), int(room["y"] + room["h"]))

    for p in placements:
        kind = p.get("type")
        region = room_region(p.get("room"))

        if kind in ("player", "pickup", "key"):
            pos = place_on_floor(grid, rng, taken, min_dist=2.0, region=region)
            entities.append({"id": p["id"], "type": kind, "pos": list(pos)})

        elif kind == "door":
            a, b = (p.get("between") or [None, None])[:2]
            tile = _corridor_midpoint(by_id.get(a), by_id.get(b))
            if tile is None:
                continue  # invalid door reference: validator will flag if it mattered
            entities.append({"id": p["id"], "type": "door",
                             "pos": [tile[0] + 0.5, tile[1] + 0.5],
                             "radius": 0.6,
                             "props": {"key_id": p.get("key_id")}})

        elif kind == "enemy_patrol":
            pos = place_on_floor(grid, rng, taken, min_dist=3.0, region=region)
            props: dict = {"waypoints": []}
            if p.get("patrol", True):
                try:
                    other = place_on_floor(grid, rng, list(taken), min_dist=3.0,
                                           region=region)
                    props["waypoints"] = [list(pos), list(other)]
                    props["speed"] = 1.8
                except ValueError:
                    pass
            if p.get("fire_interval"):
                props["fire_interval"] = max(15, int(p["fire_interval"]))
            entities.append({"id": p["id"], "type": "enemy_patrol",
                             "pos": list(pos), "props": props})

        elif kind == "goal":
            pos = place_on_floor(grid, rng, taken, min_dist=2.0, region=region)
            grid[int(pos[1]), int(pos[0])] = GOAL_ZONE

        elif kind in ("hazard_patch", "cover_patch"):
            tile_type = HAZARD if kind == "hazard_patch" else COVER
            protected = {(int(x), int(y)) for x, y in taken}
            count = int(p.get("count", 3))
            floors = [(x, y) for y, x in np.argwhere(grid == FLOOR)
                      if (x, y) not in protected]
            rng.shuffle(floors)
            for x, y in floors[:count]:
                grid[y, x] = tile_type

    return entities, grid


def _corridor_midpoint(room_a: dict | None, room_b: dict | None):
    """Middle tile of the L-corridor between two room centers, mirrors the
    carve logic in procedural.realize_layout so doors land on corridors."""
    if room_a is None or room_b is None:
        return None
    ax = int(room_a["x"] + room_a["w"] // 2)
    ay = int(room_a["y"] + room_a["h"] // 2)
    bx = int(room_b["x"] + room_b["w"] // 2)
    by = int(room_b["y"] + room_b["h"] // 2)
    tiles = [(x, ay) for x in range(min(ax, bx), max(ax, bx) + 1)]
    tiles += [(bx, y) for y in range(min(ay, by), max(ay, by) + 1)]
    return tiles[len(tiles) // 2] if tiles else None


# ---------------------------------------------------------------- helpers ----

def _slug(prompt: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", "", prompt.lower()).split()[:5]
    digest = hashlib.sha1(prompt.encode()).hexdigest()[:6]
    return "_".join(words + [digest]) if words else digest


def _extract_json(text: str) -> dict:
    """Parse the first complete JSON object in a response (handles fences,
    prose wrappers, and nested braces)."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"no JSON object in LLM response: {text[:200]!r}")
