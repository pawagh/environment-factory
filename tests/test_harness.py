"""Recorder tests: the export format IS the deliverable, so its alignment
contract (frame t = observation for action t) is tested explicitly."""

import json

import numpy as np
from PIL import Image

from engine.renderer import render_rgb
from generator.procedural import generate_procedural
from harness.recorder import record_episode
from policy.scripted import ScriptedPolicy


def test_recorded_episode_layout_and_alignment(tmp_path):
    spec = generate_procedural(seed=3, theme="arena", difficulty=0.3)
    rec = record_episode(spec, ScriptedPolicy(), out_root=tmp_path,
                         max_ticks=120)
    d = rec.directory

    assert (d / "spec.json").exists()
    assert (d / "meta.json").exists()
    assert (d / "episode.gif").exists()

    actions = [json.loads(l) for l in (d / "actions.jsonl").read_text().splitlines()]
    rewards = [json.loads(l) for l in (d / "rewards.jsonl").read_text().splitlines()]
    frames = sorted((d / "frames").glob("*.png"))

    # 1:1:1 alignment across the three streams
    assert len(actions) == len(rewards) == len(frames) == rec.result.ticks
    assert [a["tick"] for a in actions] == list(range(len(actions)))

    # actions are the six-DOF tuple
    assert all(len(a["action"]) == 6 for a in actions)

    # frame 0 is the observation BEFORE any action: identical to rendering
    # the freshly built world
    first_frame = np.asarray(Image.open(frames[0]))
    assert np.array_equal(first_frame, render_rgb(spec.build_world()))

    # rewards carry the objective vector and per-tick scalar
    assert set(rewards[0]["objectives"].keys()) == \
        {o.id for o in spec.build_objectives()}
    total = sum(r["reward"] for r in rewards)
    assert abs(total - rec.result.total_reward) < 1e-6

    meta = json.loads((d / "meta.json").read_text())
    assert meta["success"] == rec.result.success
    assert meta["action_order"][4] == "mouse_dx"


def test_recorded_episode_is_reproducible(tmp_path):
    spec = generate_procedural(seed=9, theme="hazard_corridor", difficulty=0.4)
    a = record_episode(spec, ScriptedPolicy(), out_root=tmp_path / "a",
                       max_ticks=150, make_gif=False)
    b = record_episode(spec, ScriptedPolicy(), out_root=tmp_path / "b",
                       max_ticks=150, make_gif=False)
    assert (a.directory / "actions.jsonl").read_text() == \
        (b.directory / "actions.jsonl").read_text()
    assert (a.directory / "rewards.jsonl").read_text() == \
        (b.directory / "rewards.jsonl").read_text()
