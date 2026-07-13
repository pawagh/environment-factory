"""LLM policy: Claude drives the 2D world from a structured text observation.

The observation given to Claude is ASCII, but the pipeline is identical to
the vision pipeline: the harness renders the RGB frame every tick and passes
its path in `info["frame_path"]` even though this policy doesn't read it.
Swapping in a vision policy changes nothing upstream or downstream.

Robustness contract: act() never raises. API errors, unparseable output, and
missing observations all degrade to NOOP so the harness never crashes.
"""

from __future__ import annotations

import json
import math
import re
from collections import deque

import numpy as np

from engine.actions import Action, NOOP
from .base import Policy

MODEL = "claude-sonnet-4-6"
DEFAULT_MAX_STEPS = 200     # hard step cap per episode
HISTORY_LEN = 8             # last-N actions shown to the model
LOOP_WINDOW = 12            # state hashes remembered for loop detection
LOOP_THRESHOLD = 3          # same state seen this many times => stuck

SYSTEM_PROMPT = """\
You control a player in a top-down 2D game, one action per turn.

Map legend: @ you | # wall | . floor | ~ hazard (damages) | G goal zone | o cover
K key | D closed door | d open door | * pickup | E patrolling enemy | ! projectile | x hazard zone

Coordinates: x grows right, y grows DOWN. Heading 0 rad faces +x (right);
positive heading rotates toward +y (down, i.e. clockwise on screen).
You move relative to your heading: forward moves along it, left/right strafe.
mouse_dx rotates your heading by that many radians this turn (keep |mouse_dx| <= 0.5).

Touching a key or pickup collects it. Touching a closed door opens it if you
hold its key. Avoid enemies, projectiles, and hazards.

Respond with one short line of reasoning, then a single JSON action object:
{"forward": 0 or 1, "backward": 0 or 1, "left": 0 or 1, "right": 0 or 1, "mouse_dx": float, "mouse_dy": 0}
"""


class LLMPolicy(Policy):
    def __init__(self, model: str = MODEL, max_steps: int = DEFAULT_MAX_STEPS,
                 client=None):
        self.model = model
        self.max_steps = max_steps
        self._client = client            # injectable for tests
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.action_history: deque[Action] = deque(maxlen=HISTORY_LEN)
        self.state_hashes: deque[int] = deque(maxlen=LOOP_WINDOW)
        self.scratchpad: list[str] = []  # reasoning per step, streamed by the demo
        self.last_reasoning = ""

    # ------------------------------------------------------------------ act ----

    def act(self, frame: np.ndarray, info: dict | None = None) -> Action:
        info = info or {}
        if self.steps >= self.max_steps:
            return NOOP
        self.steps += 1

        ascii_obs = info.get("ascii")
        if ascii_obs is None:
            return NOOP
        self.state_hashes.append(hash(ascii_obs))

        prompt = self._build_prompt(ascii_obs, info)
        try:
            text = self._complete(prompt)
        except Exception as exc:  # API failure degrades to NOOP, never crashes
            self.last_reasoning = f"[api error: {exc}]"
            self.scratchpad.append(self.last_reasoning)
            return NOOP

        action = self._parse_action(text)
        self.last_reasoning = _reasoning_of(text)
        self.scratchpad.append(self.last_reasoning)
        self.action_history.append(action)
        return action

    # ----------------------------------------------------------- internals ----

    def _build_prompt(self, ascii_obs: str, info: dict) -> str:
        parts = [f"Tick {info.get('tick', self.steps)}. Map:\n{ascii_obs}"]

        player = info.get("player")
        if player:
            parts.append(
                f"Your position: ({player['pos'][0]:.1f}, {player['pos'][1]:.1f}), "
                f"heading {player['props']['heading']:.2f} rad, "
                f"inventory: {player['props']['inventory'] or 'empty'}")

        objectives = info.get("objectives")
        if objectives:
            lines = [f"- [{'x' if o['done'] else ' '}] {o['description']}"
                     for o in objectives]
            parts.append("Objectives:\n" + "\n".join(lines))

        if self.action_history:
            recent = ", ".join(_short(a) for a in self.action_history)
            parts.append(f"Your last actions: {recent}")

        if info.get("frame_path"):
            parts.append(f"(RGB frame for this tick: {info['frame_path']})")

        if self.is_stuck():
            parts.append("NOTE: you appear stuck — the world state is repeating. "
                         "Try a different approach (turn around, pick another route).")

        parts.append("Next action?")
        return "\n\n".join(parts)

    def is_stuck(self) -> bool:
        if len(self.state_hashes) < LOOP_WINDOW:
            return False
        counts: dict[int, int] = {}
        for h in self.state_hashes:
            counts[h] = counts.get(h, 0) + 1
        return max(counts.values()) >= LOOP_THRESHOLD

    def _complete(self, prompt: str) -> str:
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        response = self._client.messages.create(
            model=self.model,
            max_tokens=256,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in response.content if b.type == "text")

    @staticmethod
    def _parse_action(text: str) -> Action:
        """Extract the last JSON object from the response; NOOP on failure."""
        candidates = re.findall(r"\{[^{}]*\}", text)
        for raw in reversed(candidates):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            try:
                return Action(
                    forward=_binary(data.get("forward", 0)),
                    backward=_binary(data.get("backward", 0)),
                    left=_binary(data.get("left", 0)),
                    right=_binary(data.get("right", 0)),
                    mouse_dx=_clamp(float(data.get("mouse_dx", 0.0)), 0.5),
                    mouse_dy=0.0,  # accepted but ignored in 2D
                )
            except (TypeError, ValueError):
                continue
        return NOOP


def _binary(v) -> float:
    try:
        return 1.0 if float(v) >= 0.5 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _clamp(v: float, limit: float) -> float:
    if math.isnan(v):
        return 0.0
    return max(-limit, min(limit, v))


def _reasoning_of(text: str) -> str:
    """Everything before the JSON action, for the demo's scratchpad pane."""
    idx = text.find("{")
    return (text[:idx] if idx > 0 else text).strip()


def _short(a: Action) -> str:
    keys = [k for k, v in (("fwd", a.forward), ("back", a.backward),
                           ("left", a.left), ("right", a.right)) if v]
    turn = f"turn{a.mouse_dx:+.2f}" if a.mouse_dx else ""
    return "+".join(keys + ([turn] if turn else [])) or "noop"
