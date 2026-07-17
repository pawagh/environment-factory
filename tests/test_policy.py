"""Policy tests. The scripted A* oracle is tested end-to-end on real maps
(it is the solvability validator); the LLM policy is tested with a fake
client; no API key is needed anywhere in the suite."""

import numpy as np
import pytest

from engine import physics
from engine.actions import Action, NOOP
from engine.renderer import render_ascii, render_rgb
from engine.world import GOAL_ZONE, WALL, Entity, World
from policy.base import Policy
from policy.gi_policy import GeneralIntuitionPolicy
from policy.llm_policy import LLMPolicy, LOOP_WINDOW
from policy.scripted import ScriptedPolicy, astar


def make_room(w=12, h=12, seed=0) -> World:
    grid = np.zeros((h, w), dtype=np.int64)
    grid[0, :] = grid[-1, :] = WALL
    grid[:, 0] = grid[:, -1] = WALL
    return World(grid, seed=seed)


def run_episode(world: World, policy: Policy, max_steps: int = 400) -> int:
    """Drive the world with a policy; returns steps taken."""
    policy.reset()
    for step in range(max_steps):
        frame = render_rgb(world)
        info = {"world": world, "ascii": render_ascii(world), "tick": world.tick}
        physics.step(world, policy.act(frame, info))
    return max_steps


# ------------------------------------------------------------- interface ----

def test_policy_is_abstract():
    with pytest.raises(TypeError):
        Policy()


def test_gi_policy_is_a_socket():
    policy = GeneralIntuitionPolicy()
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    with pytest.raises(NotImplementedError, match=r"\(256,256,3\)"):
        policy.act(frame)


# ---------------------------------------------------------------- astar ----

def test_astar_finds_path_in_open_room():
    world = make_room()
    world.spawn_player((2.0, 2.0))
    path = astar(world, (2.0, 2.0), (9.5, 9.5))
    assert path
    assert path[-1] == (9, 9)


def test_astar_returns_empty_when_walled_off():
    world = make_room()
    world.grid[:, 6] = WALL  # full vertical wall
    world.spawn_player((2.0, 2.0))
    assert astar(world, (2.0, 2.0), (9.5, 9.5)) == []


def test_astar_routes_around_hazard():
    from engine.world import HAZARD
    world = make_room()
    world.grid[1:11, 6] = HAZARD  # hazard curtain with a gap at the border? no, full
    world.grid[1, 6] = 0          # one safe gap at the top
    world.spawn_player((2.0, 5.0))
    path = astar(world, (2.0, 5.0), (9.5, 5.5))
    assert path
    assert (6, 1) in path  # took the safe gap instead of crossing hazards


# ------------------------------------------------------- scripted oracle ----

def test_scripted_solves_key_door_goal():
    """The canonical gated map: key behind the player, door mid-corridor,
    goal at the end. Proves the full target-priority chain works."""
    world = make_room(18, 7)
    world.grid[3, 15] = GOAL_ZONE
    world.spawn_player((2.0, 3.5))
    world.add_entity(Entity(id="key_1", type="key", pos=(4.0, 2.0)))
    world.grid[1:3, 9] = WALL    # wall segment; door plugs the remaining gap
    world.grid[5:6, 9] = WALL
    door = Entity(id="door_1", type="door", pos=(9.5, 3.5), radius=0.6,
                  props={"key_id": "key_1"})
    world.add_entity(door)

    policy = ScriptedPolicy()
    policy.reset()
    solved_at = None
    for step in range(400):
        info = {"world": world}
        physics.step(world, policy.act(render_rgb(world), info))
        px, py = world.player.pos
        if world.tile_at(px, py) == GOAL_ZONE:
            solved_at = step
            break
    assert solved_at is not None, "scripted policy failed to solve key->door->goal"
    assert "key_1" in world.player.props["inventory"]
    assert door.props.get("open", False)


def test_scripted_collects_all_pickups_then_goal():
    world = make_room()
    world.grid[9, 9] = GOAL_ZONE
    world.spawn_player((2.0, 2.0))
    world.add_entity(Entity(id="gem_1", type="pickup", pos=(8.0, 2.0)))
    world.add_entity(Entity(id="gem_2", type="pickup", pos=(2.0, 8.0)))

    policy = ScriptedPolicy()
    policy.reset()
    for _ in range(400):
        info = {"world": world}
        physics.step(world, policy.act(render_rgb(world), info))
        px, py = world.player.pos
        inv = world.player.props["inventory"]
        if world.tile_at(px, py) == GOAL_ZONE and len(inv) == 2:
            break
    assert set(world.player.props["inventory"]) == {"gem_1", "gem_2"}


def test_scripted_noops_when_nothing_to_do():
    world = make_room()  # no goal, no items
    world.spawn_player((5.0, 5.0))
    policy = ScriptedPolicy()
    assert policy.act(render_rgb(world), {"world": world}) == NOOP


# ------------------------------------------------------------ llm policy ----

class FakeClient:
    """Stands in for anthropic.Anthropic in tests."""

    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.prompts.append(kwargs["messages"][0]["content"])

                class _Block:
                    type = "text"
                    text = outer.reply

                class _Response:
                    content = [_Block()]

                return _Response()

        self.messages = _Messages()


class RaisingClient:
    class messages:
        @staticmethod
        def create(**kwargs):
            raise ConnectionError("network down")


def test_parse_action_from_reasoned_reply():
    text = ('The goal is to my right, turning toward it.\n'
            '{"forward": 1, "backward": 0, "left": 0, "right": 0, '
            '"mouse_dx": 0.3, "mouse_dy": 0}')
    action = LLMPolicy._parse_action(text)
    assert action == Action(forward=1.0, mouse_dx=0.3)


def test_parse_action_clamps_mouse_dx():
    action = LLMPolicy._parse_action('{"forward": 1, "mouse_dx": 9.0}')
    assert action.mouse_dx == 0.5


def test_parse_action_garbage_is_noop():
    assert LLMPolicy._parse_action("I have no idea what to do.") == NOOP
    assert LLMPolicy._parse_action('{"forward": "lots"}') == Action()


def test_llm_policy_acts_via_fake_client():
    policy = LLMPolicy(client=FakeClient(
        'Heading to the key. {"forward": 1, "mouse_dx": -0.2, "mouse_dy": 0}'))
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    action = policy.act(frame, {"ascii": "###\n#@#\n###", "tick": 0})
    assert action.forward == 1.0
    assert action.mouse_dx == pytest.approx(-0.2)
    assert policy.last_reasoning == "Heading to the key."
    assert policy.scratchpad == ["Heading to the key."]


def test_llm_policy_api_error_degrades_to_noop():
    policy = LLMPolicy(client=RaisingClient())
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    assert policy.act(frame, {"ascii": "###", "tick": 0}) == NOOP
    assert "api error" in policy.last_reasoning


def test_llm_policy_step_cap():
    policy = LLMPolicy(client=FakeClient('{"forward": 1}'), max_steps=3)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    info = {"ascii": "###", "tick": 0}
    for _ in range(3):
        assert policy.act(frame, info).forward == 1.0
    assert policy.act(frame, info) == NOOP  # capped


def test_loop_detection_injects_nudge():
    fake = FakeClient('{"forward": 1}')
    policy = LLMPolicy(client=fake)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    for _ in range(LOOP_WINDOW):
        policy.act(frame, {"ascii": "same-state-every-tick", "tick": 0})
    assert policy.is_stuck()
    policy.act(frame, {"ascii": "same-state-every-tick", "tick": 0})
    assert "stuck" in fake.prompts[-1]


def test_no_nudge_when_state_changes():
    fake = FakeClient('{"forward": 1}')
    policy = LLMPolicy(client=fake)
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(LOOP_WINDOW + 2):
        policy.act(frame, {"ascii": f"state-{i}", "tick": i})
    assert not policy.is_stuck()
    assert "stuck" not in fake.prompts[-1]
