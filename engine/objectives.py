"""Objectives: composable Python callables over world snapshots.

This is the ground-truth reward signal. Every check is exact code over
state — never a VLM judgment on pixels. The ObjectiveTracker evaluates all
objectives every tick and records the tick each fired, which is exactly the
per-tick label a pixel-based reward model trains against.

Semantics: achievement objectives (has_item, reached_goal, ...) latch — once
true, they stay achieved. Invariant objectives (no_hazard_contact) do not
latch; they hold until violated and can only be finally judged at episode
end. The `latch` flag on Objective encodes this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .world import GOAL_ZONE


@dataclass
class Objective:
    id: str
    description: str                     # human-readable
    check: Callable[[dict], bool]        # world snapshot -> achieved
    reward: float = 1.0
    terminal: bool = False               # episode ends when this fires
    latch: bool = True                   # once true, stays true (achievements)


# ------------------------------------------------------------- factories ----

def has_item(item_id: str, reward: float = 1.0) -> Objective:
    return Objective(
        id=f"has_{item_id}",
        description=f"Pick up {item_id}",
        check=lambda s: item_id in s["player"]["props"]["inventory"],
        reward=reward,
    )


def in_zone(zone_id: str, reward: float = 1.0) -> Objective:
    """Player is inside a zone entity's radius (any entity id works)."""
    def check(s: dict) -> bool:
        zone = s["entities"].get(zone_id)
        if zone is None:
            return False
        px, py = s["player"]["pos"]
        return math.hypot(px - zone["pos"][0], py - zone["pos"][1]) < zone["radius"]
    return Objective(id=f"in_{zone_id}", description=f"Enter zone {zone_id}",
                     check=check, reward=reward)


def reached_goal(reward: float = 1.0, terminal: bool = True) -> Objective:
    def check(s: dict) -> bool:
        px, py = s["player"]["pos"]
        return int(s["grid"][int(py), int(px)]) == GOAL_ZONE
    return Objective(id="reached_goal", description="Reach the goal zone",
                     check=check, reward=reward, terminal=terminal)


def survived_ticks(n: int, reward: float = 1.0) -> Objective:
    return Objective(
        id=f"survived_{n}",
        description=f"Survive {n} ticks",
        check=lambda s: s["tick"] >= n and s["player"]["alive"],
        reward=reward,
    )


def no_hazard_contact(reward: float = 1.0) -> Objective:
    """Invariant: true while the player has never touched a hazard."""
    return Objective(
        id="no_hazard_contact",
        description="Never touch a hazard",
        check=lambda s: s["player"]["props"]["hazard_contacts"] == 0,
        reward=reward,
        latch=False,
    )


def entity_destroyed(entity_id: str, reward: float = 1.0) -> Objective:
    def check(s: dict) -> bool:
        e = s["entities"].get(entity_id)
        return e is None or not e["alive"]
    return Objective(id=f"destroyed_{entity_id}",
                     description=f"Destroy/consume {entity_id}",
                     check=check, reward=reward)


def door_opened(door_id: str, reward: float = 1.0) -> Objective:
    def check(s: dict) -> bool:
        e = s["entities"].get(door_id)
        return e is not None and e["props"].get("open", False)
    return Objective(id=f"opened_{door_id}", description=f"Open {door_id}",
                     check=check, reward=reward)


def sequence(objectives: list[Objective], id: str = "sequence",
             reward: float = 1.0, terminal: bool = False) -> Objective:
    """Ordered completion: child i can only fire after child i-1 has fired.

    The returned check is stateful (it tracks the current index); the tracker
    calls each check exactly once per tick, in order, so determinism holds.
    """
    state = {"index": 0}

    def check(s: dict) -> bool:
        while state["index"] < len(objectives):
            if objectives[state["index"]].check(s):
                state["index"] += 1
            else:
                break
        return state["index"] >= len(objectives)

    desc = " then ".join(o.description for o in objectives)
    return Objective(id=id, description=desc, check=check,
                     reward=reward, terminal=terminal)


def before_tick(objective: Objective, n: int) -> Objective:
    """Time pressure: the wrapped objective only counts if it fires before n."""
    return Objective(
        id=f"{objective.id}_before_{n}",
        description=f"{objective.description} before tick {n}",
        check=lambda s: s["tick"] < n and objective.check(s),
        reward=objective.reward,
        terminal=objective.terminal,
    )


# --------------------------------------------------------------- tracker ----

@dataclass
class ObjectiveTracker:
    objectives: list[Objective]
    fired_at: dict[str, int] = field(default_factory=dict)
    _status: dict[str, bool] = field(default_factory=dict)

    def update(self, snapshot: dict) -> float:
        """Evaluate all objectives against a snapshot; returns reward earned
        this tick (sum of rewards of newly-fired latched objectives)."""
        earned = 0.0
        for obj in self.objectives:
            if obj.latch and self._status.get(obj.id, False):
                continue  # latched achievements stay achieved
            result = bool(obj.check(snapshot))
            if result and not self._status.get(obj.id, False):
                self.fired_at.setdefault(obj.id, snapshot["tick"])
                if obj.latch:
                    earned += obj.reward
            self._status[obj.id] = result
        return earned

    def progress(self) -> dict[str, bool]:
        return {obj.id: self._status.get(obj.id, obj.latch is False)
                for obj in self.objectives}

    def is_complete(self) -> bool:
        """All objectives currently satisfied (invariants must still hold)."""
        return all(self.progress().values())

    def is_terminal(self) -> bool:
        """A terminal objective has fired — episode should end."""
        return any(self._status.get(o.id, False)
                   for o in self.objectives if o.terminal)

    def total_reward(self) -> float:
        """Cumulative reward: latched achievements + invariants still holding."""
        total = 0.0
        for obj in self.objectives:
            if self._status.get(obj.id, False):
                total += obj.reward
        return total
