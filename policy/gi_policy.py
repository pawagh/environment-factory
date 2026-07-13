"""Drop-in socket for General Intuition's vision policy."""

from __future__ import annotations

import numpy as np

from engine.actions import Action
from .base import Policy


class GeneralIntuitionPolicy(Policy):
    """
    DROP-IN SOCKET FOR YOUR VISION POLICY.

    The harness already renders RGB frames at env.render_rgb() -> (256,256,3)
    uint8 and accepts the six-DOF Action tuple your model emits. No harness
    changes needed.

    Replace the body of act() with a call to your model.
    """

    def act(self, frame: np.ndarray, info: dict | None = None) -> Action:
        raise NotImplementedError(
            "Plug your vision policy in here. Frame shape: (256,256,3) uint8. "
            "Return Action(forward, backward, left, right, mouse_dx, mouse_dy)."
        )
