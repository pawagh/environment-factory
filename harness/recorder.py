"""Trajectory recorder: every episode becomes action-labeled training data.

runs/<env_name>_<timestamp>/
├── frames/0000.png ...          # 256x256 RGB — exactly what a vision policy sees
├── actions.jsonl                # {"tick": 0, "action": [1,0,0,0,0.05,0.0]}
├── rewards.jsonl                # {"tick": 0, "objectives": {...}, "reward": 0.0}
├── spec.json                    # the EnvironmentSpec that generated the episode
├── meta.json                    # prompt, seed, policy, success, steps, wall_time
└── episode.gif                  # rendered replay

Alignment contract: the action at tick t was chosen from the frame at
tick t; the reward line at tick t reflects the world after that action.
The reward vector doubles as the training target for the pixel reward
model (Phase 5).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from engine.objectives import ObjectiveTracker
from engine.renderer import render_rgb
from engine.world import World
from generator.spec import EnvironmentSpec
from harness.runner import EpisodeResult, run_episode
from policy.base import Policy


@dataclass
class RecordedEpisode:
    directory: Path
    result: EpisodeResult


def record_episode(spec: EnvironmentSpec, policy: Policy,
                   out_root: str | Path = "runs",
                   max_ticks: int = 200,
                   policy_name: str | None = None,
                   make_gif: bool = True) -> RecordedEpisode:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    directory = Path(out_root) / f"{spec.name}_{stamp}"
    frames_dir = directory / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames: list[Image.Image] = []
    actions_lines: list[str] = []
    rewards_lines: list[str] = []
    last_total = 0.0

    last_world: list[World] = []

    def on_tick(tick: int, world: World, action, tracker: ObjectiveTracker,
                frame) -> None:
        nonlocal last_total
        # frame is the observation action was chosen from (s_t, a_t);
        # tracker reflects the world after the action (r_t)
        actions_lines.append(json.dumps(
            {"tick": tick, "action": action.to_list()}))
        total = tracker.total_reward()
        rewards_lines.append(json.dumps(
            {"tick": tick, "objectives": tracker.progress(),
             "reward": round(total - last_total, 6)}))
        last_total = total
        img = Image.fromarray(frame)
        img.save(frames_dir / f"{tick:04d}.png")
        frames.append(img)
        last_world[:] = [world]

    start = time.time()
    result = run_episode(spec, policy, max_ticks=max_ticks, on_tick=on_tick)
    wall_time = time.time() - start
    if last_world:
        # close the replay on the final settled state (gif only — frames/
        # stays exactly 1:1 with actions.jsonl)
        frames.append(Image.fromarray(render_rgb(last_world[0])))

    (directory / "actions.jsonl").write_text("\n".join(actions_lines) + "\n")
    (directory / "rewards.jsonl").write_text("\n".join(rewards_lines) + "\n")
    spec.save(directory / "spec.json")
    (directory / "meta.json").write_text(json.dumps({
        "prompt": spec.prompt,
        "seed": spec.seed,
        "policy": policy_name or type(policy).__name__,
        "success": result.success,
        "steps": result.ticks,
        "total_reward": result.total_reward,
        "objectives_fired_at": result.fired_at,
        "wall_time_s": round(wall_time, 2),
        "fps": 20,
        "frame_shape": [256, 256, 3],
        "action_order": ["forward", "backward", "left", "right",
                         "mouse_dx", "mouse_dy"],
    }, indent=2))

    if make_gif and frames:
        frames[0].save(directory / "episode.gif", save_all=True,
                       append_images=frames[1:], duration=50, loop=0)

    return RecordedEpisode(directory=directory, result=result)
