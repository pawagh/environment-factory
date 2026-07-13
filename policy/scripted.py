"""Scripted A* oracle policy.

This is a *privileged* policy: it reads the live world from `info["world"]`
instead of pixels. Its job is to prove environments are solvable — it is run
headless by the generator's validator, and it provides a success-rate ceiling
against which learned policies can be compared.

Target order mirrors the objective structure the generator emits:
    alive keys -> alive pickups -> closed doors we hold the key for -> goal.
A* runs on the tile grid; hazard tiles are passable but expensive, so paths
avoid them unless there is no alternative.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from engine.actions import Action, NOOP
from engine.world import GOAL_ZONE, HAZARD, World
from .base import Policy

HAZARD_COST = 25.0     # crossing a hazard tile is a last resort
MAX_TURN = 0.5         # max |mouse_dx| per step (radians) — bounded like a real controller
FACING_TOLERANCE = 0.7 # move forward only when roughly facing the waypoint


class ScriptedPolicy(Policy):
    def __init__(self):
        self._path: list[tuple[int, int]] = []

    def reset(self) -> None:
        self._path = []

    def act(self, frame: np.ndarray, info: dict | None = None) -> Action:
        world: World | None = (info or {}).get("world")
        if world is None or world.player is None:
            return NOOP

        target = self._select_target(world)
        if target is None:
            return NOOP  # nothing left to do

        self._path = astar(world, world.player.pos, target)
        if not self._path:
            return NOOP  # unreachable — the validator reads this as unsolvable

        return self._steer_along(world)

    # ------------------------------------------------------------ targets ----

    def _select_target(self, world: World) -> tuple[float, float] | None:
        player = world.player
        inventory = player.props["inventory"]

        def nearest(entities):
            return min(entities, key=lambda e: _dist(player.pos, e.pos), default=None)

        keys = [e for e in world.entities.values() if e.alive and e.type == "key"]
        if keys:
            return nearest(keys).pos

        pickups = [e for e in world.entities.values() if e.alive and e.type == "pickup"]
        if pickups:
            return nearest(pickups).pos

        doors = [e for e in world.entities.values()
                 if e.alive and e.type == "door" and not e.props.get("open", False)
                 and (e.props.get("key_id") is None or e.props.get("key_id") in inventory)]
        if doors:
            return nearest(doors).pos

        goals = np.argwhere(world.grid == GOAL_ZONE)
        if len(goals):
            gy, gx = min(goals, key=lambda g: _dist(player.pos, (g[1] + 0.5, g[0] + 0.5)))
            return (float(gx) + 0.5, float(gy) + 0.5)

        return None

    # ----------------------------------------------------------- steering ----

    def _steer_along(self, world: World) -> Action:
        player = world.player
        px, py = player.pos

        # skip waypoints already reached; aim at the next one
        while self._path and _dist((px, py), _center(self._path[0])) < 0.4:
            self._path.pop(0)
        waypoint = _center(self._path[0]) if self._path else None
        if waypoint is None:
            return NOOP

        desired = math.atan2(waypoint[1] - py, waypoint[0] - px)
        diff = _angle_diff(desired, player.props["heading"])
        turn = max(-MAX_TURN, min(MAX_TURN, diff))
        forward = 1.0 if abs(diff) < FACING_TOLERANCE else 0.0
        return Action(forward=forward, mouse_dx=turn)


# ---------------------------------------------------------------- search ----

def astar(world: World, start: tuple[float, float],
          goal: tuple[float, float]) -> list[tuple[int, int]]:
    """A* over the tile grid. Returns a list of (tx, ty) tiles, or [].

    Closed doors whose key the player holds are passable (contact opens them
    en route); closed doors without a held key are solid.
    """
    start_t = (int(start[0]), int(start[1]))
    goal_t = (int(goal[0]), int(goal[1]))
    inventory = world.player.props["inventory"] if world.player else []

    blocked_doors = {
        (int(e.pos[0]), int(e.pos[1]))
        for e in world.entities.values()
        if e.alive and e.type == "door" and not e.props.get("open", False)
        and not (e.props.get("key_id") is None or e.props.get("key_id") in inventory)
    }

    def passable(t: tuple[int, int]) -> bool:
        return not world.is_solid(*t) and t not in blocked_doors

    if not passable(goal_t) and goal_t not in blocked_doors:
        return []

    def h(t):
        return abs(t[0] - goal_t[0]) + abs(t[1] - goal_t[1])

    frontier: list[tuple[float, tuple[int, int]]] = [(h(start_t), start_t)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start_t: None}
    cost: dict[tuple[int, int], float] = {start_t: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal_t:
            path = []
            node: tuple[int, int] | None = current
            while node is not None:
                path.append(node)
                node = came_from[node]
            return path[::-1][1:]  # drop the start tile
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (current[0] + dx, current[1] + dy)
            if nxt != goal_t and not passable(nxt):
                continue
            if nxt == goal_t and not passable(nxt) and nxt not in blocked_doors:
                continue
            step_cost = 1.0
            if world.tile_at(nxt[0] + 0.5, nxt[1] + 0.5) == HAZARD:
                step_cost += HAZARD_COST
            new_cost = cost[current] + step_cost
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt] = new_cost
                came_from[nxt] = current
                heapq.heappush(frontier, (new_cost + h(nxt), nxt))

    return []


def _center(tile: tuple[int, int]) -> tuple[float, float]:
    return (tile[0] + 0.5, tile[1] + 0.5)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_diff(target: float, current: float) -> float:
    d = target - current
    return math.atan2(math.sin(d), math.cos(d))
