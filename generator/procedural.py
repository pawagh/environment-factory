"""Pure-Python procedural generator.

Three jobs:
1. Fallback when LLM generation fails — the harness never hard-fails.
2. Substrate for high-volume, zero-API-cost generation (archive filling,
   batch data production).
3. Layout realization for the LLM pipeline: the LLM plans rooms and
   corridors as a graph; `realize_layout` rasterizes that plan into a
   coherent tile grid. The LLM never emits raw grids.

Templates are game-shaped on purpose: arenas with cover and patrols,
collect-under-pressure, hazard corridors, key/door gauntlets, and
projectile-dodging rooms — not mazes.
"""

from __future__ import annotations

import numpy as np

from engine.world import COVER, FLOOR, GOAL_ZONE, HAZARD, WALL
from .spec import EnvironmentSpec

THEMES = ["arena", "collect_rush", "hazard_corridor", "keydoor_gauntlet",
          "dodge_room"]

_THEME_KEYWORDS = {
    "keydoor_gauntlet": ("key", "keys", "door", "doors", "locked", "lock",
                         "gate", "unlock", "vault"),
    "hazard_corridor": ("hazard", "hazards", "lava", "corridor", "spikes",
                        "acid", "untouched"),
    "collect_rush": ("collect", "rush", "timer", "timed", "gem", "gems",
                     "coins", "pressure"),
    "dodge_room": ("dodge", "projectile", "projectiles", "turret", "turrets",
                   "bullets", "survive", "fire"),
    "arena": ("arena", "cover", "enemy", "enemies", "patrol", "patrolling",
              "combat", "ambush"),
}


def infer_theme(prompt: str, rng: np.random.Generator) -> str:
    """Keyword fallback for when the LLM semantic parse is unavailable.
    Whole-word matching — substring matching classified "cover blocks"
    as a key/door map via the 'lock' in 'blocks'."""
    import re
    words = set(re.findall(r"[a-z]+", prompt.lower()))
    best_theme, best_hits = None, 0
    for theme, keywords in _THEME_KEYWORDS.items():
        hits = sum(1 for k in keywords if k in words)
        if hits > best_hits:
            best_theme, best_hits = theme, hits
    return best_theme or str(rng.choice(THEMES))


def generate_procedural(prompt: str = "", seed: int = 0, theme: str | None = None,
                        difficulty: float = 0.5) -> EnvironmentSpec:
    """Generate a validated-shape spec (structure only — the validator still
    runs the A* oracle on it). difficulty in [0, 1] scales threats/pressure."""
    rng = np.random.default_rng(seed)
    difficulty = float(np.clip(difficulty, 0.0, 1.0))
    theme = theme or infer_theme(prompt, rng)
    builder = _TEMPLATES[theme]
    grid, entities, objectives = builder(rng, difficulty)
    spec = EnvironmentSpec(
        name=f"{theme}_{seed}",
        seed=seed,
        prompt=prompt or f"procedural {theme}",
        grid=grid.tolist(),
        entities=entities,
        objectives=objectives,
        metadata={"theme": theme, "difficulty": difficulty, "source": "procedural"},
    )
    return calibrate_time_budgets(spec, difficulty)


def calibrate_time_budgets(spec: EnvironmentSpec,
                           difficulty: float = 0.5) -> EnvironmentSpec:
    """Resolve "auto" time budgets from an oracle dry run.

    Hand-tuned tick budgets don't survive contact with real solve times, so
    time pressure is self-calibrating: strip the timers, measure how long the
    A* oracle actually needs, then set budget = oracle_ticks * slack. Higher
    difficulty means less slack. Zero API cost, deterministic.
    """
    if not _has_auto_budget(spec.objectives):
        return spec
    from harness.runner import run_episode          # local import: no cycle
    from policy.scripted import ScriptedPolicy

    relaxed = EnvironmentSpec(**{**spec.__dict__,
                                 "objectives": _strip_timers(spec.objectives)})
    result = run_episode(relaxed, ScriptedPolicy(), max_ticks=200,
                         render_frames=False)
    if not result.success:
        budget = 200  # not solvable in-budget — validator will reject anyway
    else:
        slack = 1.8 - 0.5 * difficulty      # 1.8x at easy, 1.3x at hard
        budget = int(result.ticks * slack) + 10
    spec.objectives = _fill_auto_budget(spec.objectives, budget)
    spec.metadata["time_budget"] = budget
    return spec


def _has_auto_budget(objectives: list[dict]) -> bool:
    return any(o.get("tick") == "auto" or
               _has_auto_budget(o.get("objectives", []) +
                                ([o["objective"]] if "objective" in o else []))
               for o in objectives)


def _strip_timers(objectives: list[dict]) -> list[dict]:
    """Unwrap "auto"-budget timers anywhere in the tree — the LLM
    legitimately nests before_tick inside sequences."""
    out = []
    for o in objectives:
        if o.get("type") == "before_tick" and o.get("tick") == "auto":
            out.extend(_strip_timers([o["objective"]]))
        else:
            o = dict(o)
            if "objectives" in o:
                o["objectives"] = _strip_timers(o["objectives"])
            if "objective" in o:
                o["objective"] = _strip_timers([o["objective"]])[0]
            out.append(o)
    return out


def _fill_auto_budget(objectives: list[dict], budget: int) -> list[dict]:
    out = []
    for o in objectives:
        o = dict(o)
        if o.get("tick") == "auto":
            o["tick"] = budget
        if "objectives" in o:
            o["objectives"] = _fill_auto_budget(o["objectives"], budget)
        if "objective" in o:
            o["objective"] = _fill_auto_budget([o["objective"]], budget)[0]
        out.append(o)
    return out


# ------------------------------------------------------ layout realization ----

def realize_layout(rooms: list[dict], corridors: list[list[str]],
                   width: int, height: int) -> np.ndarray:
    """Rasterize a room/corridor plan into a tile grid.

    rooms: [{"id", "x", "y", "w", "h"}, ...] in tile coordinates.
    corridors: [[room_id_a, room_id_b], ...] — carved as L-shaped, 1 wide.
    Everything starts as WALL; room interiors and corridors are carved FLOOR.
    """
    grid = np.full((height, width), WALL, dtype=np.int64)
    by_id = {r["id"]: r for r in rooms}

    for r in rooms:
        x0, y0 = max(1, int(r["x"])), max(1, int(r["y"]))
        x1 = min(width - 1, int(r["x"] + r["w"]))
        y1 = min(height - 1, int(r["y"] + r["h"]))
        grid[y0:y1, x0:x1] = FLOOR

    for a, b in corridors:
        if a not in by_id or b not in by_id:
            continue
        ax, ay = _room_center(by_id[a])
        bx, by_ = _room_center(by_id[b])
        _carve_l_corridor(grid, ax, ay, bx, by_)

    return grid


def _room_center(r: dict) -> tuple[int, int]:
    return int(r["x"] + r["w"] // 2), int(r["y"] + r["h"] // 2)


def _carve_l_corridor(grid: np.ndarray, ax: int, ay: int, bx: int, by: int) -> None:
    h, w = grid.shape
    for x in range(min(ax, bx), max(ax, bx) + 1):
        if 0 < ay < h - 1 and 0 < x < w - 1:
            grid[ay, x] = FLOOR
    for y in range(min(ay, by), max(ay, by) + 1):
        if 0 < y < h - 1 and 0 < bx < w - 1:
            grid[y, bx] = FLOOR


def open_room(width: int, height: int) -> np.ndarray:
    grid = np.full((height, width), FLOOR, dtype=np.int64)
    grid[0, :] = grid[-1, :] = WALL
    grid[:, 0] = grid[:, -1] = WALL
    return grid


def floor_positions(grid: np.ndarray) -> list[tuple[int, int]]:
    return [(int(x), int(y)) for y, x in np.argwhere(grid == FLOOR)]


def place_on_floor(grid: np.ndarray, rng: np.random.Generator,
                   taken: list[tuple[float, float]], min_dist: float = 2.0,
                   region: tuple[int, int, int, int] | None = None) -> tuple[float, float]:
    """Pick a floor tile center at least min_dist from every taken position.
    region = (x0, y0, x1, y1) restricts the search. Relaxes min_dist rather
    than failing so generation always terminates."""
    candidates = floor_positions(grid)
    if region:
        x0, y0, x1, y1 = region
        candidates = [(x, y) for x, y in candidates if x0 <= x < x1 and y0 <= y < y1]
    rng.shuffle(candidates)
    for dist in (min_dist, min_dist / 2, 0.0):
        for x, y in candidates:
            pos = (x + 0.5, y + 0.5)
            if all((pos[0] - tx) ** 2 + (pos[1] - ty) ** 2 >= dist ** 2
                   for tx, ty in taken):
                taken.append(pos)
                return pos
    raise ValueError("no floor space left to place an entity")


# --------------------------------------------------------------- templates ----

def _make_arena(rng: np.random.Generator, difficulty: float):
    """Open arena: cover blocks, patrolling enemies, pickups behind them,
    goal in a far corner."""
    size = int(14 + difficulty * 8)
    grid = open_room(size, size)

    n_cover = 3 + int(difficulty * 4)
    for _ in range(n_cover):
        cx = int(rng.integers(3, size - 4))
        cy = int(rng.integers(3, size - 4))
        cw, ch = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        grid[cy:cy + ch, cx:cx + cw] = COVER

    taken: list[tuple[float, float]] = []
    player = place_on_floor(grid, rng, taken, region=(1, 1, size // 3, size // 3))
    goal_pos = place_on_floor(grid, rng, taken, min_dist=size * 0.5,
                              region=(2 * size // 3, 2 * size // 3, size, size))
    grid[int(goal_pos[1]), int(goal_pos[0])] = GOAL_ZONE

    entities = [{"id": "player", "type": "player", "pos": list(player)}]
    objectives = []

    n_pickups = 1 + int(difficulty * 2)
    for i in range(n_pickups):
        pos = place_on_floor(grid, rng, taken, min_dist=3.0)
        entities.append({"id": f"gem_{i}", "type": "pickup", "pos": list(pos)})
        objectives.append({"type": "has_item", "item_id": f"gem_{i}"})

    n_enemies = 1 + int(difficulty * 2)
    for i in range(n_enemies):
        a = place_on_floor(grid, rng, taken, min_dist=3.0)
        b = place_on_floor(grid, rng, taken, min_dist=3.0)
        entities.append({
            "id": f"enemy_{i}", "type": "enemy_patrol", "pos": list(a),
            "props": {"waypoints": [list(a), list(b)], "speed": 1.5 + difficulty},
        })

    objectives.append({"type": "reached_goal"})
    return grid, entities, objectives


def _make_collect_rush(rng: np.random.Generator, difficulty: float):
    """Scattered pickups under a global time limit, then reach the goal."""
    size = int(13 + difficulty * 6)
    grid = open_room(size, size)
    for _ in range(int(3 + difficulty * 5)):  # scatter obstacles
        grid[int(rng.integers(2, size - 2)), int(rng.integers(2, size - 2))] = COVER

    taken: list[tuple[float, float]] = []
    player = place_on_floor(grid, rng, taken)
    entities = [{"id": "player", "type": "player", "pos": list(player)}]
    objectives = []

    n_pickups = 2 + int(difficulty * 3)
    for i in range(n_pickups):
        pos = place_on_floor(grid, rng, taken, min_dist=3.5)
        entities.append({"id": f"gem_{i}", "type": "pickup", "pos": list(pos)})

    goal_pos = place_on_floor(grid, rng, taken, min_dist=3.0)
    grid[int(goal_pos[1]), int(goal_pos[0])] = GOAL_ZONE

    # budgets are oracle-calibrated after generation (see calibrate_time_budgets)
    for i in range(n_pickups):
        objectives.append({"type": "before_tick", "tick": "auto",
                           "objective": {"type": "has_item", "item_id": f"gem_{i}"}})
    objectives.append({"type": "reached_goal"})
    return grid, entities, objectives


def _make_hazard_corridor(rng: np.random.Generator, difficulty: float):
    """Corridor crossed by hazard bands with safe gaps; touch nothing."""
    length = int(16 + difficulty * 10)
    height = 7
    grid = open_room(length, height)

    n_bands = 2 + int(difficulty * 3)
    band_xs = np.linspace(4, length - 5, n_bands).astype(int)
    for bx in band_xs:
        gap = int(rng.integers(1, height - 2))
        for y in range(1, height - 1):
            if abs(y - gap) > 0:
                grid[y, bx] = HAZARD

    taken: list[tuple[float, float]] = []
    player = (1.5, height / 2)
    taken.append(player)
    grid[height // 2, length - 2] = GOAL_ZONE

    entities = [{"id": "player", "type": "player", "pos": list(player)}]
    objectives = [{"type": "reached_goal"}, {"type": "no_hazard_contact"}]
    return grid, entities, objectives


def _make_keydoor_gauntlet(rng: np.random.Generator, difficulty: float):
    """Rooms in a chain, each gated by a door whose key is in the room before."""
    n_rooms = 2 + int(round(difficulty * 2))       # 2..4 rooms
    room_w, room_h = 6, 7
    width = n_rooms * (room_w + 1) + 1
    height = room_h + 2

    rooms = [{"id": f"r{i}", "x": 1 + i * (room_w + 1), "y": 1,
              "w": room_w, "h": room_h} for i in range(n_rooms)]
    corridors = [[f"r{i}", f"r{i+1}"] for i in range(n_rooms - 1)]
    grid = realize_layout(rooms, corridors, width, height)

    taken: list[tuple[float, float]] = []
    r0 = rooms[0]
    player = place_on_floor(grid, np.random.default_rng(rng.integers(1 << 31)), taken,
                            region=(r0["x"], r0["y"], r0["x"] + 2, r0["y"] + room_h))
    entities = [{"id": "player", "type": "player", "pos": list(player)}]
    objectives = []
    chain = []

    for i in range(n_rooms - 1):
        room = rooms[i]
        key_pos = place_on_floor(grid, rng, taken, min_dist=2.0,
                                 region=(room["x"], room["y"],
                                         room["x"] + room_w, room["y"] + room_h))
        entities.append({"id": f"key_{i}", "type": "key", "pos": list(key_pos)})
        # door sits mid-corridor between room i and i+1
        door_x = room["x"] + room_w + 0.5
        door_y = 1 + room_h // 2 + 0.5
        entities.append({"id": f"door_{i}", "type": "door",
                         "pos": [door_x, door_y], "radius": 0.6,
                         "props": {"key_id": f"key_{i}"}})
        chain.append({"type": "has_item", "item_id": f"key_{i}"})
        chain.append({"type": "door_opened", "door_id": f"door_{i}"})

    last = rooms[-1]
    gx = last["x"] + room_w - 2
    gy = 1 + room_h // 2
    grid[gy, gx] = GOAL_ZONE

    objectives.append({"type": "sequence", "id": "key_chain", "objectives": chain})
    objectives.append({"type": "reached_goal"})
    return grid, entities, objectives


def _make_dodge_room(rng: np.random.Generator, difficulty: float):
    """Cross the room to the goal while emplacements fire at you — untouched."""
    size = int(14 + difficulty * 6)
    grid = open_room(size, size)

    # cover to duck behind
    for _ in range(3 + int(difficulty * 3)):
        cx = int(rng.integers(3, size - 4))
        cy = int(rng.integers(3, size - 4))
        grid[cy, cx:cx + int(rng.integers(1, 3))] = COVER

    taken: list[tuple[float, float]] = []
    player = place_on_floor(grid, rng, taken, region=(1, 1, 4, size))
    grid[int(rng.integers(2, size - 2)), size - 2] = GOAL_ZONE

    entities = [{"id": "player", "type": "player", "pos": list(player)}]

    n_turrets = 1 + int(difficulty * 2)
    for i in range(n_turrets):
        pos = place_on_floor(grid, rng, taken, min_dist=5.0,
                             region=(size // 2, 1, size, size))
        # staggered intervals: synchronized volleys from multiple angles are
        # nearly undodgeable and would tank the validated yield
        fire = int(40 - difficulty * 15) + 7 * i
        entities.append({
            "id": f"turret_{i}", "type": "enemy_patrol", "pos": list(pos),
            "props": {"waypoints": [], "fire_interval": fire},
        })

    objectives = [{"type": "reached_goal"}, {"type": "no_hazard_contact"}]
    return grid, entities, objectives


_TEMPLATES = {
    "arena": _make_arena,
    "collect_rush": _make_collect_rush,
    "hazard_corridor": _make_hazard_corridor,
    "keydoor_gauntlet": _make_keydoor_gauntlet,
    "dodge_room": _make_dodge_room,
}
