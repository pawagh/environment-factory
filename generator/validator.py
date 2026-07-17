"""Validation gauntlet, every spec passes this before it exists.

Three gates, in cost order:
1. Schema: types, bounds, id uniqueness, objective vocabulary.
2. Spatial: no entities inside walls, player not overlapping anything,
   patrol waypoints on floor.
3. Dynamic: the scripted A* oracle must actually complete the objectives
   in a headless episode (zero API cost), and must not solve it trivially , 
   the difficulty floor. This follows current practice (Agentic PCG 2026):
   static structural checks plus dynamic validation by a deterministic agent.

Failures return machine-readable errors that the pipeline feeds back to the
LLM for repair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from engine.world import ENTITY_TYPES, FLOOR, GOAL_ZONE, HAZARD, SOLID_TILES
from harness.runner import run_episode
from policy.scripted import ScriptedPolicy
from .spec import OBJECTIVE_VOCABULARY, EnvironmentSpec

MAX_GRID_SIDE = 32
MIN_GRID_SIDE = 5
MIN_SOLVE_TICKS = 25       # difficulty floor: trivially-solved envs are rejected
DEFAULT_MAX_TICKS = 200    # oracle budget == the standard episode budget, so
                           # "valid" means solvable within a recorded episode


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    solve_ticks: int | None = None      # oracle ticks to success
    oracle_reward: float | None = None

    def summary(self) -> str:
        return "valid" if self.ok else "; ".join(self.errors)


def validate(spec: EnvironmentSpec, check_solvable: bool = True,
             min_solve_ticks: int = MIN_SOLVE_TICKS) -> ValidationResult:
    errors = _schema_errors(spec)
    if errors:
        return ValidationResult(False, errors)
    errors = _spatial_errors(spec)
    if errors:
        return ValidationResult(False, errors)
    if not check_solvable:
        return ValidationResult(True)
    return _solvability(spec, min_solve_ticks)


# ---------------------------------------------------------------- schema ----

def _schema_errors(spec: EnvironmentSpec) -> list[str]:
    errors = []
    grid = np.asarray(spec.grid)
    if grid.ndim != 2:
        return [f"grid must be 2D, got shape {grid.shape}"]
    h, w = grid.shape
    if not (MIN_GRID_SIDE <= h <= MAX_GRID_SIDE and MIN_GRID_SIDE <= w <= MAX_GRID_SIDE):
        errors.append(f"grid is {w}x{h}; sides must be {MIN_GRID_SIDE}..{MAX_GRID_SIDE}")
    if not np.isin(grid, list(range(5))).all():
        errors.append("grid contains unknown tile values (valid: 0..4)")

    ids = [e.get("id") for e in spec.entities]
    if len(ids) != len(set(ids)):
        errors.append("duplicate entity ids")
    players = [e for e in spec.entities if e.get("type") == "player"]
    if len(players) != 1:
        errors.append(f"expected exactly 1 player entity, got {len(players)}")

    for e in spec.entities:
        if e.get("type") not in ENTITY_TYPES:
            errors.append(f"entity {e.get('id')}: unknown type {e.get('type')!r}")
        pos = e.get("pos", None)
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            errors.append(f"entity {e.get('id')}: pos must be [x, y]")

    entity_ids = set(ids)
    for o in spec.objectives:
        errors.extend(_objective_errors(o, entity_ids))
    if not spec.objectives:
        errors.append("spec has no objectives")
    return errors


def _objective_errors(o: dict, entity_ids: set) -> list[str]:
    kind = o.get("type")
    if kind not in OBJECTIVE_VOCABULARY:
        return [f"unknown objective type {kind!r} (valid: {OBJECTIVE_VOCABULARY})"]
    errors = []
    if kind == "has_item" and o.get("item_id") not in entity_ids:
        errors.append(f"has_item references missing entity {o.get('item_id')!r}")
    if kind == "door_opened" and o.get("door_id") not in entity_ids:
        errors.append(f"door_opened references missing entity {o.get('door_id')!r}")
    if kind == "before_tick":
        if not isinstance(o.get("tick"), (int, float)) or o.get("tick", 0) <= 0:
            errors.append("before_tick needs a positive tick")
        errors.extend(_objective_errors(o.get("objective", {}), entity_ids))
    if kind == "sequence":
        for child in o.get("objectives", []):
            errors.extend(_objective_errors(child, entity_ids))
        if not o.get("objectives"):
            errors.append("sequence has no children")
    return errors


# --------------------------------------------------------------- spatial ----

def _spatial_errors(spec: EnvironmentSpec) -> list[str]:
    errors = []
    grid = np.asarray(spec.grid)
    h, w = grid.shape

    def tile(x: float, y: float) -> int:
        ix, iy = int(x), int(y)
        if 0 <= iy < h and 0 <= ix < w:
            return int(grid[iy, ix])
        return -1

    positions: dict[str, tuple[float, float]] = {}
    for e in spec.entities:
        x, y = e["pos"]
        eid = e["id"]
        positions[eid] = (x, y)
        t = tile(x, y)
        if t == -1:
            errors.append(f"entity {eid} at ({x}, {y}) is outside the grid")
        elif t in SOLID_TILES and e["type"] != "door":
            errors.append(f"entity {eid} at ({x}, {y}) is inside a wall")
        for wp in e.get("props", {}).get("waypoints", []):
            if tile(wp[0], wp[1]) in SOLID_TILES or tile(wp[0], wp[1]) == -1:
                errors.append(f"entity {eid} waypoint {wp} is not on open floor")

    player = next(e for e in spec.entities if e["type"] == "player")
    px, py = player["pos"]
    for e in spec.entities:
        if e["id"] == "player" or e["type"] == "projectile":
            continue
        dist = math.hypot(px - e["pos"][0], py - e["pos"][1])
        if dist < 0.35 + float(e.get("radius", 0.4)):
            errors.append(f"player spawns overlapping {e['id']}")

    if any(o.get("type") == "reached_goal" or _mentions_goal(o) for o in spec.objectives):
        if not (grid == GOAL_ZONE).any():
            errors.append("objectives require a goal but grid has no GOAL_ZONE tile")
    return errors


def _mentions_goal(o: dict) -> bool:
    if o.get("type") == "before_tick":
        return _mentions_goal(o.get("objective", {}))
    if o.get("type") == "sequence":
        return any(_mentions_goal(c) for c in o.get("objectives", []))
    return o.get("type") == "reached_goal"


# ------------------------------------------------------------ solvability ----

def _solvability(spec: EnvironmentSpec, min_solve_ticks: int) -> ValidationResult:
    """Run the A* oracle headless. Solvable AND non-trivial or rejected.

    The difficulty floor follows the UED finding that environments an agent
    solves instantly carry no learning signal (Rutherford et al. 2024) , 
    true learnability selection needs the student's success rate, which is
    the consumer's policy; we export oracle difficulty per spec instead.
    """
    try:
        result = run_episode(spec, ScriptedPolicy(),
                             max_ticks=DEFAULT_MAX_TICKS, render_frames=False)
    except Exception as exc:
        return ValidationResult(False, [f"episode crashed: {exc}"])

    if not result.success:
        unmet = [k for k, v in result.progress.items() if not v]
        return ValidationResult(
            False, [f"oracle could not complete objectives (unmet: {unmet})"],
            solve_ticks=result.ticks)
    if result.ticks < min_solve_ticks:
        return ValidationResult(
            False, [f"too easy: oracle solved in {result.ticks} ticks "
                    f"(floor: {min_solve_ticks})"],
            solve_ticks=result.ticks)
    return ValidationResult(True, solve_ticks=result.ticks,
                            oracle_reward=result.total_reward)
