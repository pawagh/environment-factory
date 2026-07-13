"""Fixed-timestep physics: 20 FPS to match the MIRA reference.

step() is the only mutation point for world state. Determinism contract:
same initial world (same seed) + same action sequence => identical final
snapshot. Nothing in here may read wall-clock time or unseeded randomness.
"""

from __future__ import annotations

import math

from .actions import Action
from .world import HAZARD, World, Entity

DT = 1.0 / 20.0
PLAYER_SPEED = 4.0          # tiles / second
PROJECTILE_SPEED = 6.0      # tiles / second
DEFAULT_PROJECTILE_TTL = 60  # ticks
CONTACT_EPS = 0.05          # resting contact counts as touching: collision
                            # resolution parks the player exactly at the sum
                            # of radii, so triggers need a small tolerance


def step(world: World, action: Action, dt: float = DT) -> None:
    """Advance the world by one fixed timestep."""
    player = world.player
    if player is not None and player.alive:
        _apply_player_action(world, player, action, dt)

    for entity in list(world.entities.values()):
        if not entity.alive:
            continue
        if entity.type == "enemy_patrol":
            _step_patrol(world, entity, dt)
        elif entity.type == "projectile":
            _step_projectile(world, entity, dt)

    if player is not None and player.alive:
        _resolve_triggers(world, player)

    world.tick += 1


# ---------------------------------------------------------------- player ----

def _apply_player_action(world: World, player: Entity, action: Action, dt: float) -> None:
    heading = player.props["heading"] + action.mouse_dx  # mouse_dy ignored (2D)
    player.props["heading"] = math.atan2(math.sin(heading), math.cos(heading))

    # forward/backward along heading, left/right strafe perpendicular to it
    fwd = action.forward - action.backward
    strafe = action.right - action.left
    dx = math.cos(heading) * fwd - math.sin(heading) * strafe
    dy = math.sin(heading) * fwd + math.cos(heading) * strafe
    norm = math.hypot(dx, dy)
    if norm > 1e-9:
        dx, dy = dx / norm, dy / norm
        _move_circle(world, player, dx * PLAYER_SPEED * dt, dy * PLAYER_SPEED * dt)


def _move_circle(world: World, entity: Entity, dx: float, dy: float) -> None:
    """Circle-vs-tile collision (AABB tiles) with slide response.

    Axes are resolved independently: blocked on x still slides along y and
    vice versa. Closed doors are treated as solid circles.
    """
    x, y = entity.pos
    nx = _resolve_axis(world, entity, x + dx, y, axis="x")
    ny = _resolve_axis(world, entity, nx, y + dy, axis="y")
    entity.pos = (nx, ny)


def _resolve_axis(world: World, entity: Entity, x: float, y: float, axis: str) -> float:
    r = entity.radius
    # tile overlap test over the circle's bounding box
    for ty in range(int(y - r), int(y + r) + 1):
        for tx in range(int(x - r), int(x + r) + 1):
            if not world.is_solid(tx, ty):
                continue
            if not _circle_intersects_tile(x, y, r, tx, ty):
                continue
            if axis == "x":
                x = tx - r - 1e-6 if x < tx + 0.5 else tx + 1 + r + 1e-6
            else:
                y = ty - r - 1e-6 if y < ty + 0.5 else ty + 1 + r + 1e-6
    # closed doors block like solid circles
    for door in world.solid_entities():
        if door.id == entity.id:
            continue
        ddx, ddy = x - door.pos[0], y - door.pos[1]
        dist = math.hypot(ddx, ddy)
        min_dist = r + door.radius
        if 1e-9 < dist < min_dist:
            if axis == "x" and abs(ddx) > 1e-9:
                x = door.pos[0] + math.copysign(min_dist, ddx)
            elif axis == "y" and abs(ddy) > 1e-9:
                y = door.pos[1] + math.copysign(min_dist, ddy)
    return x if axis == "x" else y


def _circle_intersects_tile(cx: float, cy: float, r: float, tx: int, ty: int) -> bool:
    nearest_x = max(tx, min(cx, tx + 1))
    nearest_y = max(ty, min(cy, ty + 1))
    return (cx - nearest_x) ** 2 + (cy - nearest_y) ** 2 < r * r


# --------------------------------------------------------------- enemies ----

def _step_patrol(world: World, enemy: Entity, dt: float) -> None:
    """Waypoint patrol with simple lerp movement; loops over the list."""
    waypoints = enemy.props.get("waypoints", [])
    if waypoints:
        idx = enemy.props.setdefault("waypoint_index", 0)
        speed = enemy.props.get("speed", 2.0)
        tx, ty = waypoints[idx]
        dx, dy = tx - enemy.pos[0], ty - enemy.pos[1]
        dist = math.hypot(dx, dy)
        step_len = speed * dt
        if dist <= step_len:
            enemy.pos = (float(tx), float(ty))
            enemy.props["waypoint_index"] = (idx + 1) % len(waypoints)
        else:
            enemy.pos = (enemy.pos[0] + dx / dist * step_len,
                         enemy.pos[1] + dy / dist * step_len)

    # optional projectile emitter: fires at the player every fire_interval ticks
    interval = enemy.props.get("fire_interval")
    if interval and world.player is not None and world.player.alive:
        if world.tick % int(interval) == 0:
            _fire_projectile(world, enemy)


def _fire_projectile(world: World, source: Entity) -> None:
    px, py = world.player.pos
    dx, dy = px - source.pos[0], py - source.pos[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return
    proj_id = f"proj_{source.id}_{world.tick}"
    world.add_entity(Entity(
        id=proj_id, type="projectile", pos=source.pos,
        vel=(dx / dist * PROJECTILE_SPEED, dy / dist * PROJECTILE_SPEED),
        radius=0.15,
        props={"ttl": DEFAULT_PROJECTILE_TTL, "source": source.id},
    ))


def _step_projectile(world: World, proj: Entity, dt: float) -> None:
    """Straight-line travel; despawn on wall hit or after ttl ticks."""
    x = proj.pos[0] + proj.vel[0] * dt
    y = proj.pos[1] + proj.vel[1] * dt
    proj.pos = (x, y)
    proj.props["ttl"] = proj.props.get("ttl", DEFAULT_PROJECTILE_TTL) - 1
    if proj.props["ttl"] <= 0 or world.is_solid(int(x), int(y)):
        proj.alive = False


# -------------------------------------------------------------- triggers ----

def _resolve_triggers(world: World, player: Entity) -> None:
    """Circle-vs-circle entity overlaps and hazard-tile contact."""
    px, py = player.pos

    if world.tile_at(px, py) == HAZARD:
        player.props["hazard_contacts"] += 1

    for entity in list(world.entities.values()):
        if not entity.alive or entity.id == player.id:
            continue
        dist = math.hypot(px - entity.pos[0], py - entity.pos[1])
        if dist >= player.radius + entity.radius + CONTACT_EPS:
            continue

        if entity.type in ("pickup", "key"):
            entity.alive = False
            player.props["inventory"].append(entity.id)
        elif entity.type == "door":
            _try_open_door(player, entity)
        elif entity.type in ("enemy_patrol", "projectile"):
            player.props["hazard_contacts"] += 1
            if entity.type == "projectile":
                entity.alive = False
        elif entity.type == "hazard_zone":
            player.props["hazard_contacts"] += 1


def _try_open_door(player: Entity, door: Entity) -> None:
    """A door opens on contact if the player holds its key (or needs none)."""
    if door.props.get("open", False):
        return
    key_id = door.props.get("key_id")
    if key_id is None or key_id in player.props["inventory"]:
        door.props["open"] = True
