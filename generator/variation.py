"""Mutation operators: the cheap engine of variation.

ACCEL's core move — evolving curricula by editing existing levels rather
than generating from scratch — is still how bulk variation is produced in
2025-26 systems. Every mutation here is pure Python on the spec (zero API
cost); the validator re-certifies each mutant, and the archive decides
whether it earned a place.

mutate() is direction-aware: positive difficulty_delta prefers pressure-
increasing edits, negative prefers relief. This is what `make it harder`
in the demo calls.
"""

from __future__ import annotations

import copy

import numpy as np

from engine.world import COVER, FLOOR, GOAL_ZONE, HAZARD, WALL
from .procedural import calibrate_time_budgets, floor_positions, place_on_floor
from .spec import EnvironmentSpec


def mutate(spec: EnvironmentSpec, seed: int,
           difficulty_delta: float = 0.0) -> EnvironmentSpec:
    """One random (seeded) edit of a spec. Returns a NEW unvalidated spec."""
    rng = np.random.default_rng(seed)
    if difficulty_delta > 0:
        pool = _HARDER
    elif difficulty_delta < 0:
        pool = _EASIER
    else:
        pool = _NEUTRAL
    mutated = copy.deepcopy(spec)
    op = pool[int(rng.integers(len(pool)))]
    op(mutated, rng)

    # collapse mutation chains: lineage lives in metadata["parent"]
    mutated.name = f"{spec.name.split('_m')[0]}_m{seed & 0xFFFFFF:06x}"
    mutated.metadata = {**spec.metadata, "source": "mutation",
                        "parent": spec.name, "mutation": op.__name__.lstrip("_")}
    new_difficulty = float(np.clip(
        spec.metadata.get("difficulty", 0.5) + difficulty_delta, 0.0, 1.0))
    mutated.metadata["difficulty"] = new_difficulty
    return calibrate_time_budgets(_reset_auto_budgets(mutated), new_difficulty)


def _reset_auto_budgets(spec: EnvironmentSpec) -> EnvironmentSpec:
    """Re-open timed objectives for recalibration after a structural edit."""
    def reopen(o: dict) -> dict:
        o = dict(o)
        if o.get("type") == "before_tick":
            o["tick"] = "auto"
        return o
    spec.objectives = [reopen(o) for o in spec.objectives]
    return spec


# ------------------------------------------------------------- operators ----
# Each operator edits the spec in place. They must keep entity/objective
# consistency; anything they get wrong is caught by the validator.

def _grid(spec: EnvironmentSpec) -> np.ndarray:
    return np.asarray(spec.grid)


def _taken(spec: EnvironmentSpec) -> list[tuple[float, float]]:
    return [tuple(e["pos"]) for e in spec.entities]


def _next_id(spec: EnvironmentSpec, prefix: str) -> str:
    existing = {e["id"] for e in spec.entities}
    i = 0
    while f"{prefix}_{i}" in existing:
        i += 1
    return f"{prefix}_{i}"


def _add_enemy(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    grid = _grid(spec)
    taken = _taken(spec)
    try:
        a = place_on_floor(grid, rng, taken, min_dist=3.0)
    except ValueError:
        return
    eid = _next_id(spec, "enemy")
    if rng.random() < 0.5:  # patroller
        try:
            b = place_on_floor(grid, rng, taken, min_dist=3.0)
        except ValueError:
            b = a
        props = {"waypoints": [list(a), list(b)], "speed": float(1.5 + rng.random())}
    else:                    # stationary turret
        props = {"waypoints": [], "fire_interval": int(rng.integers(25, 45))}
    spec.entities.append({"id": eid, "type": "enemy_patrol", "pos": list(a),
                          "props": props})


def _remove_enemy(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    enemies = [e for e in spec.entities if e["type"] == "enemy_patrol"]
    if enemies:
        victim = enemies[int(rng.integers(len(enemies)))]
        spec.entities.remove(victim)


def _add_pickup(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    grid = _grid(spec)
    try:
        pos = place_on_floor(grid, rng, _taken(spec), min_dist=2.5)
    except ValueError:
        return
    eid = _next_id(spec, "gem")
    spec.entities.append({"id": eid, "type": "pickup", "pos": list(pos)})
    spec.objectives.insert(0, {"type": "has_item", "item_id": eid})


def _remove_pickup(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    pickups = [e for e in spec.entities if e["type"] == "pickup"]
    if len(pickups) < 2:
        return  # keep at least one thing to do
    victim = pickups[int(rng.integers(len(pickups)))]
    spec.entities.remove(victim)
    spec.objectives = [o for o in spec.objectives
                       if not _objective_targets(o, victim["id"])]


def _objective_targets(o: dict, entity_id: str) -> bool:
    if o.get("item_id") == entity_id or o.get("door_id") == entity_id:
        return True
    if "objective" in o:
        return _objective_targets(o["objective"], entity_id)
    return any(_objective_targets(c, entity_id) for c in o.get("objectives", []))


def _add_hazard_patch(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    grid = _grid(spec)
    floors = floor_positions(grid)
    if not floors:
        return
    protected = {(int(x), int(y)) for x, y in _taken(spec)}
    cx, cy = floors[int(rng.integers(len(floors)))]
    for _ in range(int(rng.integers(2, 6))):
        x = int(np.clip(cx + rng.integers(-1, 2), 1, grid.shape[1] - 2))
        y = int(np.clip(cy + rng.integers(-1, 2), 1, grid.shape[0] - 2))
        if grid[y, x] == FLOOR and (x, y) not in protected:
            grid[y, x] = HAZARD
    spec.grid = grid.tolist()


def _remove_hazards(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    grid = _grid(spec)
    hazards = np.argwhere(grid == HAZARD)
    if len(hazards) == 0:
        return
    for y, x in hazards[rng.random(len(hazards)) < 0.5]:
        grid[y, x] = FLOOR
    spec.grid = grid.tolist()


def _add_cover(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    grid = _grid(spec)
    floors = floor_positions(grid)
    protected = {(int(x), int(y)) for x, y in _taken(spec)}
    rng.shuffle(floors)
    placed = 0
    for x, y in floors:
        if placed >= 2:
            break
        if (x, y) not in protected and grid[y, x] == FLOOR:
            grid[y, x] = COVER
            placed += 1
    spec.grid = grid.tolist()


def _speed_up_enemies(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    for e in spec.entities:
        props = e.get("props", {})
        if "speed" in props:
            props["speed"] = float(min(3.5, props["speed"] * 1.3))
        if "fire_interval" in props:
            props["fire_interval"] = max(15, int(props["fire_interval"] * 0.8))


def _slow_down_enemies(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    for e in spec.entities:
        props = e.get("props", {})
        if "speed" in props:
            props["speed"] = float(max(0.8, props["speed"] * 0.75))
        if "fire_interval" in props:
            props["fire_interval"] = int(props["fire_interval"] * 1.3)


def _move_entity(spec: EnvironmentSpec, rng: np.random.Generator) -> None:
    movable = [e for e in spec.entities
               if e["type"] in ("pickup", "key", "enemy_patrol")]
    if not movable:
        return
    entity = movable[int(rng.integers(len(movable)))]
    grid = _grid(spec)
    taken = [tuple(e["pos"]) for e in spec.entities if e is not entity]
    try:
        entity["pos"] = list(place_on_floor(grid, rng, taken, min_dist=2.5))
    except ValueError:
        return
    if entity["type"] == "enemy_patrol" and entity["props"].get("waypoints"):
        try:
            b = place_on_floor(grid, rng, taken, min_dist=3.0)
        except ValueError:
            b = tuple(entity["pos"])
        entity["props"]["waypoints"] = [list(entity["pos"]), list(b)]


_HARDER = [_add_enemy, _add_hazard_patch, _speed_up_enemies, _add_pickup]
_EASIER = [_remove_enemy, _remove_hazards, _slow_down_enemies, _add_cover]
_NEUTRAL = [_add_enemy, _remove_enemy, _add_pickup, _remove_pickup,
            _add_hazard_patch, _remove_hazards, _add_cover, _move_entity,
            _speed_up_enemies, _slow_down_enemies]

# named ops for targeted edits ("add a patrolling enemy" in the demo)
NAMED_MUTATIONS = {
    "add_enemy": _add_enemy, "remove_enemy": _remove_enemy,
    "add_pickup": _add_pickup, "remove_pickup": _remove_pickup,
    "add_hazard": _add_hazard_patch, "remove_hazard": _remove_hazards,
    "add_cover": _add_cover, "move_entity": _move_entity,
    "speed_up": _speed_up_enemies, "slow_down": _slow_down_enemies,
}


def apply_named_mutation(spec: EnvironmentSpec, op_name: str,
                         seed: int) -> EnvironmentSpec:
    """Targeted single edit (demo refinement path). Returns a NEW spec,
    recalibrated but unvalidated — callers re-validate."""
    rng = np.random.default_rng(seed)
    mutated = copy.deepcopy(spec)
    NAMED_MUTATIONS[op_name](mutated, rng)
    mutated.name = f"{spec.name.split('_m')[0]}_m{seed & 0xFFFFFF:06x}"
    mutated.metadata = {**spec.metadata, "source": "mutation",
                        "parent": spec.name, "mutation": op_name}
    return calibrate_time_budgets(_reset_auto_budgets(mutated),
                                  mutated.metadata.get("difficulty", 0.5))
