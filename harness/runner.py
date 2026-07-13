"""Episode runner: drives any Policy through a spec-built world.

One loop for everything — solvability validation (headless, no callbacks),
trajectory recording (Phase 4 recorder plugs in via on_tick), and the live
demo (pygame plugs in the same way). The tick order here defines the data
alignment: the action logged at tick t was chosen from the frame rendered
at tick t, and rewards at tick t reflect the world after that action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from engine import physics
from engine.actions import Action
from engine.objectives import ObjectiveTracker
from engine.renderer import render_ascii, render_rgb
from engine.world import World
from generator.spec import EnvironmentSpec
from policy.base import Policy

DEFAULT_MAX_TICKS = 200


@dataclass
class EpisodeResult:
    success: bool                 # all objectives satisfied at episode end
    ticks: int
    total_reward: float
    fired_at: dict[str, int]      # objective id -> tick it fired
    progress: dict[str, bool]
    actions: list[Action] = field(default_factory=list)


def run_episode(spec: EnvironmentSpec, policy: Policy,
                max_ticks: int = DEFAULT_MAX_TICKS,
                on_tick: Callable[..., None] | None = None,
                render_frames: bool = True) -> EpisodeResult:
    """on_tick(tick, world, action, tracker, frame) fires after each step.
    `frame` is the pre-action frame the policy chose `action` from — saving
    (frame, action) pairs from here yields correctly aligned training data.
    `world`/`tracker` reflect the state after the action (reward labels)."""
    world = spec.build_world()
    objectives = spec.build_objectives()
    tracker = ObjectiveTracker(objectives)
    policy.reset()
    tracker.update(world.snapshot())  # tick-0 baseline (invariants start true)

    actions: list[Action] = []
    obj_meta = [{"id": o.id, "description": o.description} for o in objectives]

    for tick in range(max_ticks):
        frame = render_rgb(world) if render_frames else None
        progress = tracker.progress()
        info = {
            "world": world,
            "ascii": render_ascii(world),
            "tick": world.tick,
            "player": world.player.to_dict() if world.player else None,
            "objectives": [{**m, "done": progress[m["id"]]} for m in obj_meta],
        }
        action = policy.act(frame, info)
        actions.append(action)
        physics.step(world, action)
        tracker.update(world.snapshot())

        if on_tick is not None:
            on_tick(tick, world, action, tracker, frame)

        if tracker.is_terminal() or tracker.is_complete():
            break

    return EpisodeResult(
        success=tracker.is_complete(),
        ticks=world.tick,
        total_reward=tracker.total_reward(),
        fired_at=dict(tracker.fired_at),
        progress=tracker.progress(),
        actions=actions,
    )
