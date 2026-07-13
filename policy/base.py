"""Policy interface — matches General Intuition's internal policy signature."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from engine.actions import Action


class Policy(ABC):
    """
    Matches General Intuition's internal policy interface.
    Observation: rendered RGB frame (H, W, 3) uint8
    Action: six-DOF controller output
        (move_forward, move_backward, move_left, move_right, mouse_dx, mouse_dy)

    `info` is an optional side-channel of privileged/auxiliary data (ASCII
    observation, objective progress, the live world for oracle policies). A
    pure vision policy ignores it — the frame alone must be sufficient.
    """

    @abstractmethod
    def act(self, frame: np.ndarray, info: dict | None = None) -> Action: ...

    def reset(self) -> None:
        """Called at episode start. Stateless policies need not override."""
