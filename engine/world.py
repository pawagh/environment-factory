"""World state: static tile grid + dynamic entities.

Tiles are the static layer (walls, hazards, goal zones). Entities are the
dynamic layer with float positions and velocities, so timing, movement, and
projectiles are expressible. All world mutation happens in physics.step();
this module is pure state.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

# Tile types
FLOOR = 0
WALL = 1
HAZARD = 2
GOAL_ZONE = 3
COVER = 4

TILE_NAMES = {FLOOR: "floor", WALL: "wall", HAZARD: "hazard",
              GOAL_ZONE: "goal_zone", COVER: "cover"}

# Tiles that block movement. COVER blocks movement but not projectiles?
# Keeping it simple and legible: COVER blocks both movement and projectiles , 
# it exists so enemies/projectiles can be dodged around it.
SOLID_TILES = {WALL, COVER}

ENTITY_TYPES = {"player", "pickup", "enemy_patrol", "projectile", "door",
                "key", "hazard_zone"}


@dataclass
class Entity:
    id: str
    type: str
    pos: tuple[float, float]          # tile units, float
    vel: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.35
    props: dict = field(default_factory=dict)
    alive: bool = True

    def to_dict(self) -> dict:
        return {"id": self.id, "type": self.type, "pos": self.pos,
                "vel": self.vel, "radius": self.radius,
                "props": copy.deepcopy(self.props), "alive": self.alive}


class World:
    """Holds the tile grid, entity dict, tick counter, and the player."""

    def __init__(self, grid: np.ndarray, seed: int = 0):
        assert grid.ndim == 2, "grid must be 2D (rows, cols) = (y, x)"
        self.grid = grid.astype(np.int64)
        self.entities: dict[str, Entity] = {}
        self.tick = 0
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.player: Entity | None = None

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    def add_entity(self, entity: Entity) -> Entity:
        if entity.id in self.entities:
            raise ValueError(f"duplicate entity id: {entity.id}")
        self.entities[entity.id] = entity
        if entity.type == "player":
            entity.props.setdefault("heading", 0.0)
            entity.props.setdefault("inventory", [])
            entity.props.setdefault("hazard_contacts", 0)
            self.player = entity
        return entity

    def spawn_player(self, pos: tuple[float, float]) -> Entity:
        return self.add_entity(Entity(id="player", type="player", pos=pos))

    def tile_at(self, x: float, y: float) -> int:
        """Tile under a world coordinate; out-of-bounds reads as WALL."""
        ix, iy = int(x), int(y)
        if 0 <= iy < self.height and 0 <= ix < self.width:
            return int(self.grid[iy, ix])
        return WALL

    def is_solid(self, tx: int, ty: int, *, for_entity: Entity | None = None) -> bool:
        """Whether tile (tx, ty) blocks movement."""
        if not (0 <= ty < self.height and 0 <= tx < self.width):
            return True
        return int(self.grid[ty, tx]) in SOLID_TILES

    def solid_entities(self) -> list[Entity]:
        """Entities that block movement (closed doors)."""
        return [e for e in self.entities.values()
                if e.alive and e.type == "door" and not e.props.get("open", False)]

    def snapshot(self) -> dict:
        """Deep-copied dict of full state. Objectives evaluate against this."""
        return {
            "tick": self.tick,
            "seed": self.seed,
            "grid": self.grid.copy(),
            "entities": {eid: e.to_dict() for eid, e in self.entities.items()},
            "player": self.player.to_dict() if self.player else None,
        }
