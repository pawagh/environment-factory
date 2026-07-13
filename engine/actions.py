"""Action space.

This dataclass exactly mirrors General Intuition's internal action space:
    move_forward, move_backward, move_left, move_right, mouse_dx, mouse_dy

In this 2D top-down engine, `mouse_dx` rotates the player's facing direction
(radians per step) and `mouse_dy` is accepted and ignored — it is kept so a
policy emitting the full six-DOF tuple plugs in without an adapter layer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    forward: float = 0.0   # 0.0 or 1.0
    backward: float = 0.0
    left: float = 0.0
    right: float = 0.0
    mouse_dx: float = 0.0  # radians, applied to player heading
    mouse_dy: float = 0.0  # unused in 2D, kept for interface parity

    def to_list(self) -> list[float]:
        """Serialization order matches the six-DOF tuple in actions.jsonl."""
        return [self.forward, self.backward, self.left, self.right,
                self.mouse_dx, self.mouse_dy]

    @classmethod
    def from_list(cls, values: list[float]) -> "Action":
        return cls(*values)


NOOP = Action()
