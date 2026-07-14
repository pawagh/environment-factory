"""Generator tests: procedural templates, validator gates, descriptors,
mutations, archive coverage, and the LLM pipeline driven by a fake client —
the whole suite runs with zero API calls."""

import json

import numpy as np
import pytest

from generator.archive import Archive, random_baseline
from generator.descriptors import compute_descriptors
from generator.pipeline import GenerationPipeline, _extract_json
from generator.procedural import THEMES, generate_procedural, realize_layout
from generator.spec import EnvironmentSpec
from generator.validator import validate
from generator.variation import mutate
from engine.world import FLOOR, WALL


# ------------------------------------------------------------- procedural ----

@pytest.mark.parametrize("theme", THEMES)
def test_procedural_templates_validate(theme):
    passed = sum(validate(generate_procedural(seed=s, theme=theme)).ok
                 for s in range(6))
    assert passed >= 4, f"{theme}: only {passed}/6 seeds validated"


def test_procedural_is_deterministic():
    a = generate_procedural(seed=11, theme="arena", difficulty=0.5)
    b = generate_procedural(seed=11, theme="arena", difficulty=0.5)
    assert a.to_json() == b.to_json()


def test_spec_json_roundtrip():
    spec = generate_procedural(seed=3, theme="keydoor_gauntlet")
    clone = EnvironmentSpec.from_json(spec.to_json())
    assert clone.to_json() == spec.to_json()
    world = clone.build_world()
    assert world.player is not None
    assert len(clone.build_objectives()) == len(spec.objectives)


def test_realize_layout_carves_rooms_and_corridors():
    rooms = [{"id": "r0", "x": 1, "y": 1, "w": 4, "h": 4},
             {"id": "r1", "x": 9, "y": 7, "w": 4, "h": 4}]
    grid = realize_layout(rooms, [["r0", "r1"]], 14, 12)
    assert grid[2, 2] == FLOOR and grid[8, 10] == FLOOR   # room interiors
    assert grid[0, 0] == WALL
    # corridor connects the rooms: flood fill from r0 must reach r1
    from policy.scripted import astar
    from engine.world import World
    world = World(grid)
    world.spawn_player((2.5, 2.5))
    assert astar(world, (2.5, 2.5), (10.5, 8.5))


# --------------------------------------------------------------- validator ----

def test_validator_rejects_entity_in_wall():
    spec = generate_procedural(seed=1, theme="arena")
    spec.entities.append({"id": "bad", "type": "pickup", "pos": [0.5, 0.5]})
    result = validate(spec)
    assert not result.ok
    assert any("wall" in e for e in result.errors)


def test_validator_rejects_unknown_objective():
    spec = generate_procedural(seed=1, theme="arena")
    spec.objectives.append({"type": "vibes_are_good"})
    result = validate(spec)
    assert not result.ok


def test_validator_rejects_missing_reference():
    spec = generate_procedural(seed=1, theme="arena")
    spec.objectives.append({"type": "has_item", "item_id": "ghost"})
    assert not validate(spec).ok


def test_validator_rejects_unsolvable():
    spec = generate_procedural(seed=1, theme="arena")
    grid = np.asarray(spec.grid)
    px = int(spec.entities[0]["pos"][0])
    grid[:, px + 1] = WALL  # wall the player off from everything
    spec.grid = grid.tolist()
    result = validate(spec)
    assert not result.ok


def test_validator_difficulty_floor():
    spec = generate_procedural(seed=1, theme="arena")
    result = validate(spec, min_solve_ticks=100000)
    assert not result.ok
    assert any("too easy" in e for e in result.errors)


# ---------------------------------------------------- descriptors/mutation ----

def test_descriptors_shape_and_cells():
    spec = generate_procedural(seed=2, theme="keydoor_gauntlet")
    v = validate(spec)
    d = compute_descriptors(spec, v.solve_ticks)
    assert d.chain_depth >= 2          # key -> door chain
    assert 0 <= d.hazard_coverage <= 1
    assert len(d.cell()) == 6


def test_mutation_produces_different_valid_spec():
    spec = generate_procedural(seed=4, theme="arena")
    child = mutate(spec, seed=99, difficulty_delta=0.15)
    assert child.name != spec.name
    assert child.metadata["parent"] == spec.name
    # not asserting validity — the validator's job — but shape must hold
    assert any(e["type"] == "player" for e in child.entities)


def test_archive_beats_random_at_same_budget():
    archive = Archive()
    stats = archive.fill(budget=40, seed=5)
    base = random_baseline(budget=40, seed=5)
    assert stats["cells_filled"] > 0
    assert stats["cells_filled"] >= base["cells_filled"]


def test_archive_rejects_same_cell_duplicates():
    archive = Archive()
    spec = generate_procedural(seed=6, theme="arena")
    assert archive.try_add(spec)
    clone = EnvironmentSpec.from_json(spec.to_json())
    clone.name = "clone"
    assert not archive.try_add(clone)   # identical behavior -> same cell


def test_archive_save_load_roundtrip(tmp_path):
    archive = Archive()
    archive.fill(budget=15, seed=8)
    archive.save(tmp_path / "arch")
    loaded = Archive.load(tmp_path / "arch")
    assert len(loaded.cells) == len(archive.cells)
    assert loaded.curriculum(3)


def test_curriculum_is_difficulty_ordered():
    archive = Archive()
    archive.fill(budget=60, seed=9)
    specs = archive.curriculum(5)
    ticks = [s.metadata["solve_ticks"] for s in specs]
    assert ticks == sorted(ticks)
    assert len(set(s.name for s in specs)) == len(specs)


# ----------------------------------------------------------- llm pipeline ----

class FakeLLM:
    """Returns canned JSON per stage, keyed by stage marker in the prompt."""

    def __init__(self, replies: dict[str, str], wrap: str = "{text}"):
        self.replies = replies
        self.wrap = wrap
        self.calls: list[str] = []
        outer = self

        class _Messages:
            def create(self, **kwargs):
                prompt = kwargs["messages"][0]["content"]
                outer.calls.append(prompt)
                for marker, reply in outer.replies.items():
                    if marker in prompt:
                        text = outer.wrap.format(text=reply)
                        break
                else:
                    text = "{}"

                class _Block:
                    type = "text"
                _Block.text = text

                class _Response:
                    content = [_Block()]
                return _Response()

        self.messages = _Messages()


GOOD_REPLIES = {
    "Stage 1": json.dumps({
        "theme": "arena", "size_hint": "medium",
        "entities": [{"kind": "enemy_patrol", "count": 1}],
        "goals": ["collect the gem", "reach the goal"],
        "constraints": []}),
    "Stage 2": json.dumps({
        "width": 16, "height": 16,
        "rooms": [{"id": "r0", "x": 1, "y": 1, "w": 14, "h": 14}],
        "corridors": []}),
    "Stage 3": json.dumps({"placements": [
        {"id": "player", "type": "player", "room": "r0"},
        {"id": "gem_0", "type": "pickup", "room": "r0"},
        {"id": "enemy_0", "type": "enemy_patrol", "room": "r0", "patrol": True},
        {"id": "goal", "type": "goal", "room": "r0"},
        {"id": "cover", "type": "cover_patch", "room": "r0", "count": 4}]}),
    "Stage 4": json.dumps({"objectives": [
        {"type": "has_item", "item_id": "gem_0"},
        {"type": "reached_goal"}]}),
}


def test_pipeline_generates_valid_spec_from_llm(tmp_path):
    fake = FakeLLM(GOOD_REPLIES)
    pipe = GenerationPipeline(client=fake, cache_dir=tmp_path)
    spec, report = pipe.generate("an arena with a gem and an enemy", seed=1)
    assert report.source == "llm"
    assert validate(spec).ok
    assert report.llm_calls == 4
    assert spec.metadata["source"] == "llm"


def test_pipeline_parses_json_wrapped_in_prose(tmp_path):
    fake = FakeLLM(GOOD_REPLIES, wrap="Here is the plan:\n```json\n{text}\n```")
    pipe = GenerationPipeline(client=fake, cache_dir=tmp_path)
    spec, report = pipe.generate("arena with prose-wrapped replies", seed=1)
    assert report.source == "llm"
    assert validate(spec).ok


def test_pipeline_cache_hit_makes_zero_calls(tmp_path):
    fake = FakeLLM(GOOD_REPLIES)
    pipe = GenerationPipeline(client=fake, cache_dir=tmp_path)
    _, first = pipe.generate("cache me", seed=1)
    assert first.source == "llm"
    _, second = pipe.generate("cache me", seed=1)
    assert second.source == "cache"
    assert second.llm_calls == 0


def test_pipeline_falls_back_to_procedural_on_garbage(tmp_path):
    fake = FakeLLM({})  # every stage returns "{}" -> unusable
    pipe = GenerationPipeline(client=fake, cache_dir=tmp_path)
    spec, report = pipe.generate("hazard corridor with lava", seed=2)
    assert report.source == "procedural_fallback"
    assert validate(spec).ok           # the fallback is still a valid env
    assert report.attempts == 3        # tried repair before giving up


def test_pipeline_repair_feeds_errors_back(tmp_path):
    # Stage 4 binds an objective to a missing entity -> validation fails ->
    # the repair prompt must contain the validator error.
    bad = dict(GOOD_REPLIES)
    bad["Stage 4"] = json.dumps({"objectives": [
        {"type": "has_item", "item_id": "nonexistent_gem"},
        {"type": "reached_goal"}]})
    fake = FakeLLM(bad)
    pipe = GenerationPipeline(client=fake, cache_dir=tmp_path)
    spec, report = pipe.generate("arena that needs repair", seed=3)
    assert report.source == "procedural_fallback"   # fake never fixes itself
    repair_prompts = [c for c in fake.calls if "FAILED VALIDATION" in c]
    assert repair_prompts
    assert any("nonexistent_gem" in c for c in repair_prompts)


def test_extract_json_variants():
    assert _extract_json('{"a": 1}') == {"a": 1}
    assert _extract_json('prose {"a": {"b": [1, 2]}} more') == {"a": {"b": [1, 2]}}
    assert _extract_json('```json\n{"x": "y"}\n```') == {"x": "y"}
    with pytest.raises(ValueError):
        _extract_json("no json here")


def test_calibrate_handles_nested_auto_budgets():
    """LLMs legitimately nest before_tick("auto") inside sequences; the
    calibrator must resolve them at any depth (regression: int('auto'))."""
    from generator.procedural import calibrate_time_budgets
    spec = generate_procedural(seed=3, theme="arena", difficulty=0.3)
    spec.objectives = [
        {"type": "sequence", "id": "chain", "objectives": [
            {"type": "before_tick", "tick": "auto",
             "objective": {"type": "has_item", "item_id": "gem_0"}},
        ]},
        {"type": "reached_goal"},
    ]
    out = calibrate_time_budgets(spec, 0.5)
    nested = out.objectives[0]["objectives"][0]
    assert isinstance(nested["tick"], int) and nested["tick"] > 0
