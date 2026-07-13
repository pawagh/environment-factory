"""Behavioral descriptors: EnvironmentSpec -> feature vector.

These are the axes of the MAP-Elites archive (Mouret & Clune 2015). Two
environments are "different" if they land in different cells of descriptor
space — that is the working definition of diversity here, and coverage of
this space is the metric that separates "many environments" from "diverse
environments".

All descriptors are computed from the spec and one oracle run — no API
calls, no pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.world import FLOOR, GOAL_ZONE, HAZARD, WALL
from .spec import EnvironmentSpec

DESCRIPTOR_NAMES = ["solve_ticks", "chain_depth", "threat_density",
                    "hazard_coverage", "open_ratio", "interactions"]

# bin edges per descriptor (values are clipped into the outer bins)
BINS = {
    "solve_ticks": [55, 95, 145],         # 4 bins within the 200-tick budget
    "chain_depth": [1, 2, 4],             # 4 bins: none/single/double/deep
    "threat_density": [0.5, 1.5, 3.0],    # per 100 floor tiles
    "hazard_coverage": [0.01, 0.06, 0.15],
    "open_ratio": [0.45, 0.7],            # 3 bins: corridors/rooms/arena
    "interactions": [2, 4, 6],            # pickups+keys+doors touched
}


@dataclass(frozen=True)
class Descriptors:
    solve_ticks: float
    chain_depth: float
    threat_density: float
    hazard_coverage: float
    open_ratio: float
    interactions: float

    def as_dict(self) -> dict[str, float]:
        return {n: float(getattr(self, n)) for n in DESCRIPTOR_NAMES}

    def cell(self) -> tuple[int, ...]:
        """Discretize into an archive cell index."""
        return tuple(int(np.digitize(getattr(self, n), BINS[n]))
                     for n in DESCRIPTOR_NAMES)


def compute_descriptors(spec: EnvironmentSpec, solve_ticks: int) -> Descriptors:
    grid = np.asarray(spec.grid)
    interior = grid[1:-1, 1:-1]
    n_interior = max(1, interior.size)
    n_floorish = max(1, int(np.isin(interior, [FLOOR, HAZARD, GOAL_ZONE]).sum()))

    threats = sum(1 for e in spec.entities
                  if e["type"] == "enemy_patrol" or
                  e.get("props", {}).get("fire_interval"))
    interactive = sum(1 for e in spec.entities
                      if e["type"] in ("pickup", "key", "door"))
    has_goal = bool((grid == GOAL_ZONE).any())

    return Descriptors(
        solve_ticks=float(solve_ticks),
        chain_depth=float(_chain_depth(spec.objectives)),
        threat_density=100.0 * threats / n_floorish,
        hazard_coverage=float((interior == HAZARD).sum()) / n_interior,
        open_ratio=float((interior != WALL).sum()) / n_interior,
        interactions=float(interactive + int(has_goal)),
    )


def _chain_depth(objectives: list[dict]) -> int:
    """Longest forced ordering in the objective structure. A bare goal is 0;
    each sequence child and each timed wrapper adds a step."""
    depth = 0
    for o in objectives:
        if o.get("type") == "sequence":
            depth = max(depth, len(o.get("objectives", [])))
        elif o.get("type") == "before_tick":
            depth = max(depth, 1 + _chain_depth([o.get("objective", {})]))
    return depth
