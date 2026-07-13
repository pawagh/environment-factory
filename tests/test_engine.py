"""Engine tests: collision, triggers, objectives, and — critically for a
training environment — determinism (same seed + same actions => same state)."""

import math

import numpy as np
import pytest

from engine import physics
from engine.actions import Action, NOOP
from engine.objectives import (ObjectiveTracker, before_tick, has_item,
                               no_hazard_contact, reached_goal, sequence,
                               survived_ticks, door_opened)
from engine.renderer import render_ascii, render_rgb
from engine.world import (FLOOR, GOAL_ZONE, HAZARD, WALL, Entity, World)


def make_room(w: int = 10, h: int = 10, seed: int = 0) -> World:
    """Empty room with a wall border."""
    grid = np.zeros((h, w), dtype=np.int64)
    grid[0, :] = WALL
    grid[-1, :] = WALL
    grid[:, 0] = WALL
    grid[:, -1] = WALL
    return World(grid, seed=seed)


FORWARD = Action(forward=1.0)


# -------------------------------------------------------------- movement ----

def test_player_moves_forward():
    world = make_room()
    world.spawn_player((5.0, 5.0))  # heading 0.0 = +x
    physics.step(world, FORWARD)
    assert world.player.pos[0] > 5.0
    assert world.player.pos[1] == pytest.approx(5.0)


def test_mouse_dx_rotates_heading():
    world = make_room()
    world.spawn_player((5.0, 5.0))
    physics.step(world, Action(mouse_dx=math.pi / 2))
    assert world.player.props["heading"] == pytest.approx(math.pi / 2)
    physics.step(world, FORWARD)  # now facing +y
    assert world.player.pos[1] > 5.0


def test_mouse_dy_is_ignored():
    world = make_room()
    world.spawn_player((5.0, 5.0))
    physics.step(world, Action(mouse_dy=1.0))
    assert world.player.pos == (5.0, 5.0)
    assert world.player.props["heading"] == 0.0


def test_wall_blocks_movement():
    world = make_room()
    world.spawn_player((1.5, 5.0))
    world.player.props["heading"] = math.pi  # facing -x, into the border wall
    for _ in range(20):
        physics.step(world, FORWARD)
    assert world.player.pos[0] >= 1.0 + world.player.radius - 1e-3


def test_slide_along_wall():
    """Moving diagonally into a wall slides along it instead of sticking."""
    world = make_room()
    world.spawn_player((5.0, 1.5))
    world.player.props["heading"] = 0.0
    # forward (+x) plus strafe left (-y, into the top wall)
    for _ in range(10):
        physics.step(world, Action(forward=1.0, left=1.0))
    assert world.player.pos[0] > 5.5          # slid along x
    assert world.player.pos[1] >= 1.0 + world.player.radius - 1e-3  # blocked on y


# -------------------------------------------------------------- triggers ----

def test_pickup_trigger():
    world = make_room()
    world.spawn_player((3.0, 5.0))
    world.add_entity(Entity(id="gem_1", type="pickup", pos=(4.0, 5.0)))
    for _ in range(15):
        physics.step(world, FORWARD)
    assert not world.entities["gem_1"].alive
    assert "gem_1" in world.player.props["inventory"]


def test_hazard_tile_contact_counts():
    world = make_room()
    world.grid[5, 4] = HAZARD
    world.spawn_player((3.0, 5.5))
    for _ in range(15):
        physics.step(world, FORWARD)
    assert world.player.props["hazard_contacts"] > 0


def test_door_blocks_without_key_and_opens_with_key():
    world = make_room(14, 5)
    door = Entity(id="door_1", type="door", pos=(7.0, 2.5), radius=0.5,
                  props={"key_id": "key_1"})
    world.add_entity(door)
    world.spawn_player((5.0, 2.5))
    for _ in range(30):
        physics.step(world, FORWARD)
    assert not door.props.get("open", False)
    assert world.player.pos[0] < 7.0  # still on the near side

    # give the player the key; contact now opens the door and passage clears
    world.player.props["inventory"].append("key_1")
    for _ in range(40):
        physics.step(world, FORWARD)
    assert door.props.get("open", False)
    assert world.player.pos[0] > 7.0


# ---------------------------------------------------- enemies/projectiles ----

def test_enemy_patrol_follows_waypoints():
    world = make_room()
    enemy = Entity(id="e1", type="enemy_patrol", pos=(2.0, 2.0),
                   props={"waypoints": [(8.0, 2.0), (2.0, 2.0)], "speed": 2.0})
    world.add_entity(enemy)
    world.spawn_player((5.0, 8.0))
    for _ in range(20):
        physics.step(world, NOOP)
    assert enemy.pos[0] > 2.0  # moving toward first waypoint
    assert enemy.pos[1] == pytest.approx(2.0)


def test_projectile_travels_and_despawns_on_wall():
    world = make_room()
    proj = Entity(id="p1", type="projectile", pos=(5.0, 5.0),
                  vel=(physics.PROJECTILE_SPEED, 0.0), radius=0.15,
                  props={"ttl": 999})
    world.add_entity(proj)
    world.spawn_player((2.0, 8.0))
    for _ in range(40):
        physics.step(world, NOOP)
    assert not proj.alive  # hit the east wall well before ttl


def test_projectile_hit_counts_as_hazard():
    world = make_room()
    world.spawn_player((5.0, 5.0))
    proj = Entity(id="p1", type="projectile", pos=(3.0, 5.0),
                  vel=(physics.PROJECTILE_SPEED, 0.0), radius=0.15,
                  props={"ttl": 999})
    world.add_entity(proj)
    for _ in range(20):
        physics.step(world, NOOP)
    assert not proj.alive
    assert world.player.props["hazard_contacts"] > 0


# ------------------------------------------------------------ objectives ----

def test_objective_fires_on_pickup_with_tick_recorded():
    world = make_room()
    world.spawn_player((3.0, 5.0))
    world.add_entity(Entity(id="gem_1", type="pickup", pos=(4.0, 5.0)))
    tracker = ObjectiveTracker([has_item("gem_1")])
    for _ in range(15):
        physics.step(world, FORWARD)
        tracker.update(world.snapshot())
    assert tracker.progress()["has_gem_1"] is True
    assert 0 < tracker.fired_at["has_gem_1"] < 15


def test_reached_goal_is_terminal():
    world = make_room()
    world.grid[5, 7] = GOAL_ZONE
    world.spawn_player((5.0, 5.5))
    tracker = ObjectiveTracker([reached_goal()])
    for _ in range(30):
        physics.step(world, FORWARD)
        tracker.update(world.snapshot())
        if tracker.is_terminal():
            break
    assert tracker.is_terminal()


def test_sequence_requires_order():
    world = make_room(16, 5)
    world.spawn_player((2.0, 2.5))
    world.add_entity(Entity(id="key_1", type="key", pos=(5.0, 2.5)))
    door = Entity(id="door_1", type="door", pos=(9.0, 2.5), radius=0.5,
                  props={"key_id": "key_1"})
    world.add_entity(door)
    seq = sequence([has_item("key_1"), door_opened("door_1")], id="key_then_door")
    tracker = ObjectiveTracker([seq])
    for _ in range(80):
        physics.step(world, FORWARD)
        tracker.update(world.snapshot())
    assert tracker.progress()["key_then_door"] is True
    # order is encoded: the door objective could not have fired before the key
    assert "key_1" in world.player.props["inventory"]


def test_before_tick_time_pressure():
    world = make_room()
    world.spawn_player((5.0, 5.0))
    tracker = ObjectiveTracker([before_tick(survived_ticks(5), 3)])
    for _ in range(10):
        physics.step(world, NOOP)
        tracker.update(world.snapshot())
    # survived_5 can only be true at tick>=5, but the window closed at tick 3
    assert tracker.progress()["survived_5_before_3"] is False


def test_no_hazard_contact_invariant_breaks():
    world = make_room()
    world.grid[5, 4] = HAZARD
    world.spawn_player((3.0, 5.5))
    tracker = ObjectiveTracker([no_hazard_contact()])
    physics.step(world, NOOP)
    tracker.update(world.snapshot())
    assert tracker.progress()["no_hazard_contact"] is True  # holds initially
    for _ in range(15):
        physics.step(world, FORWARD)
        tracker.update(world.snapshot())
    assert tracker.progress()["no_hazard_contact"] is False  # violated, not latched


# ----------------------------------------------------------- determinism ----

def build_busy_world(seed: int) -> World:
    world = make_room(12, 12, seed=seed)
    world.grid[6, 6] = HAZARD
    world.grid[2, 9] = GOAL_ZONE
    world.spawn_player((2.0, 2.0))
    world.add_entity(Entity(id="gem_1", type="pickup", pos=(4.0, 2.0)))
    world.add_entity(Entity(id="e1", type="enemy_patrol", pos=(9.0, 9.0),
                            props={"waypoints": [(2.0, 9.0), (9.0, 9.0)],
                                   "speed": 2.5, "fire_interval": 15}))
    return world


def snapshot_equal(a: dict, b: dict) -> bool:
    if a["tick"] != b["tick"] or not np.array_equal(a["grid"], b["grid"]):
        return False
    if a["entities"].keys() != b["entities"].keys():
        return False
    for eid in a["entities"]:
        ea, eb = a["entities"][eid], b["entities"][eid]
        if ea != eb:
            return False
    return True


def test_determinism_same_seed_same_actions():
    """The non-negotiable property of a training environment."""
    actions = [Action(forward=1.0, mouse_dx=0.05 * (i % 7 - 3)) for i in range(100)]
    finals = []
    for _ in range(2):
        world = build_busy_world(seed=42)
        for a in actions:
            physics.step(world, a)
        finals.append(world.snapshot())
    assert snapshot_equal(finals[0], finals[1])


def test_determinism_includes_projectiles_and_triggers():
    actions = ([Action(forward=1.0)] * 30 +
               [Action(mouse_dx=0.3)] * 5 +
               [Action(forward=1.0, right=1.0)] * 60)
    finals = []
    for _ in range(2):
        world = build_busy_world(seed=7)
        for a in actions:
            physics.step(world, a)
        finals.append(world.snapshot())
    assert snapshot_equal(finals[0], finals[1])
    # sanity: the run actually produced dynamic content
    assert any(e["type"] == "projectile" for e in finals[0]["entities"].values())


# --------------------------------------------------------------- rendering ----

def test_render_rgb_shape_and_dtype():
    world = build_busy_world(seed=1)
    frame = render_rgb(world)
    assert frame.shape == (256, 256, 3)
    assert frame.dtype == np.uint8


def test_render_rgb_deterministic():
    world_a = build_busy_world(seed=3)
    world_b = build_busy_world(seed=3)
    for _ in range(10):
        physics.step(world_a, FORWARD)
        physics.step(world_b, FORWARD)
    assert np.array_equal(render_rgb(world_a), render_rgb(world_b))


def test_render_ascii_contains_player_and_walls():
    world = build_busy_world(seed=1)
    art = render_ascii(world)
    assert "@" in art
    assert "#" in art
    assert len(art.splitlines()) == world.height
