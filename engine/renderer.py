"""Rendering: RGB frames (the critical path), ASCII (LLM policy), pygame (demo).

render_rgb() is what a vision policy consumes: 256x256x3 uint8, top-down,
distinct colors per tile/entity type. The LLM policy reads render_ascii()
instead, but frames are produced every tick regardless of which policy is
driving, so recorded trajectories are always vision-ready.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .world import COVER, FLOOR, GOAL_ZONE, HAZARD, WALL, World

FRAME_SIZE = 256

TILE_COLORS = {
    FLOOR: (34, 34, 40),
    WALL: (110, 110, 125),
    HAZARD: (170, 40, 40),
    GOAL_ZONE: (40, 160, 90),
    COVER: (80, 70, 50),
}

ENTITY_COLORS = {
    "player": (80, 170, 255),
    "pickup": (255, 210, 60),
    "enemy_patrol": (235, 90, 60),
    "projectile": (255, 140, 200),
    "door": (150, 100, 40),
    "key": (255, 250, 140),
    "hazard_zone": (200, 60, 60),
}

TILE_CHARS = {FLOOR: ".", WALL: "#", HAZARD: "~", GOAL_ZONE: "G", COVER: "o"}

ENTITY_CHARS = {
    "player": "@",
    "pickup": "*",
    "enemy_patrol": "E",
    "projectile": "!",
    "door": "D",
    "key": "K",
    "hazard_zone": "x",
}


BACKDROP = (18, 18, 22)  # letterbox color outside the map


def render_rgb(world: World, size: int = FRAME_SIZE) -> np.ndarray:
    """Render the world as (size, size, 3) uint8 — the vision-policy input.
    Non-square maps are centered (letterboxed) so the map always sits in the
    middle of the frame at a uniform tile scale."""
    img = Image.new("RGB", (size, size), BACKDROP)
    draw = ImageDraw.Draw(img)
    scale = size / max(world.width, world.height)
    ox = (size - world.width * scale) / 2
    oy = (size - world.height * scale) / 2

    draw.rectangle([ox, oy, ox + world.width * scale, oy + world.height * scale],
                   fill=TILE_COLORS[FLOOR])
    for ty in range(world.height):
        for tx in range(world.width):
            tile = int(world.grid[ty, tx])
            if tile == FLOOR:
                continue
            draw.rectangle(
                [ox + tx * scale, oy + ty * scale,
                 ox + (tx + 1) * scale, oy + (ty + 1) * scale],
                fill=TILE_COLORS[tile],
            )

    # entities on top; player last so it is never occluded
    ordered = sorted(world.entities.values(), key=lambda e: e.type == "player")
    for e in ordered:
        if not e.alive:
            continue
        color = ENTITY_COLORS.get(e.type, (255, 255, 255))
        if e.type == "door" and e.props.get("open", False):
            color = tuple(c // 3 for c in color)  # open doors fade out
        x, y = ox + e.pos[0] * scale, oy + e.pos[1] * scale
        r = e.radius * scale
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)
        if e.type == "player":
            # heading indicator so facing direction is visible in pixels
            h = e.props.get("heading", 0.0)
            draw.line([x, y, x + math.cos(h) * r * 1.8, y + math.sin(h) * r * 1.8],
                      fill=(255, 255, 255), width=max(1, int(scale / 8)))

    return np.asarray(img, dtype=np.uint8)


def render_ascii(world: World) -> str:
    """Character grid for the LLM policy and terminal output."""
    rows = [[TILE_CHARS[int(world.grid[ty, tx])] for tx in range(world.width)]
            for ty in range(world.height)]
    ordered = sorted(world.entities.values(), key=lambda e: e.type == "player")
    for e in ordered:
        if not e.alive:
            continue
        tx, ty = int(e.pos[0]), int(e.pos[1])
        if 0 <= ty < world.height and 0 <= tx < world.width:
            char = ENTITY_CHARS.get(e.type, "?")
            if e.type == "door" and e.props.get("open", False):
                char = "d"  # open door
            rows[ty][tx] = char
    return "\n".join("".join(row) for row in rows)


def render_pygame(world: World, surface) -> None:
    """Draw onto a pygame surface for the live demo. Imported lazily so the
    headless paths (tests, batch generation) never need a display."""
    import pygame

    w, h = surface.get_size()
    scale = min(w, h) / max(world.width, world.height)
    ox = (w - world.width * scale) / 2
    oy = (h - world.height * scale) / 2
    surface.fill(BACKDROP)
    pygame.draw.rect(surface, TILE_COLORS[FLOOR],
                     (ox, oy, world.width * scale, world.height * scale))

    for ty in range(world.height):
        for tx in range(world.width):
            tile = int(world.grid[ty, tx])
            if tile == FLOOR:
                continue
            pygame.draw.rect(surface, TILE_COLORS[tile],
                             (ox + tx * scale, oy + ty * scale, scale + 1, scale + 1))

    ordered = sorted(world.entities.values(), key=lambda e: e.type == "player")
    for e in ordered:
        if not e.alive:
            continue
        color = ENTITY_COLORS.get(e.type, (255, 255, 255))
        if e.type == "door" and e.props.get("open", False):
            color = tuple(c // 3 for c in color)
        x, y = ox + e.pos[0] * scale, oy + e.pos[1] * scale
        r = max(2, e.radius * scale)
        pygame.draw.circle(surface, color, (x, y), r)
        if e.type == "player":
            hd = e.props.get("heading", 0.0)
            pygame.draw.line(surface, (255, 255, 255), (x, y),
                             (x + math.cos(hd) * r * 1.8, y + math.sin(hd) * r * 1.8), 2)
