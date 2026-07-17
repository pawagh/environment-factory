"""EnvironmentSpec: the engine-agnostic description of an environment.

A spec is pure data and is JSON-serializable both ways. The 2D engine, the 3D
exporter, the archive, and the recorder all consume the same spec, which is
what makes the generator engine-agnostic.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from engine.objectives import (Objective, before_tick, door_opened, has_item,
                               no_hazard_contact, reached_goal, sequence,
                               survived_ticks)
from engine.world import Entity, World


@dataclass
class EnvironmentSpec:
    name: str
    seed: int
    prompt: str                       # the text that produced this env
    grid: list[list[int]]             # tile array, row-major (y, x)
    entities: list[dict]              # engine Entity kwargs
    objectives: list[dict]            # objective factory calls, see build_objectives
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------- json ----

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "EnvironmentSpec":
        return cls(**json.loads(text))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EnvironmentSpec":
        return cls.from_json(Path(path).read_text())

    # ----------------------------------------------------------- engine ----

    def build_world(self) -> World:
        world = World(np.array(self.grid, dtype=np.int64), seed=self.seed)
        for kwargs in self.entities:
            entity = Entity(
                id=kwargs["id"], type=kwargs["type"],
                pos=tuple(kwargs["pos"]),
                vel=tuple(kwargs.get("vel", (0.0, 0.0))),
                radius=float(kwargs.get("radius", _default_radius(kwargs["type"]))),
                props={k: v for k, v in kwargs.get("props", {}).items()},
            )
            # waypoints arrive as lists from JSON; the engine expects tuples
            if "waypoints" in entity.props:
                entity.props["waypoints"] = [tuple(w) for w in entity.props["waypoints"]]
            world.add_entity(entity)
        return world

    def build_objectives(self) -> list[Objective]:
        return [_build_objective(o) for o in self.objectives]


def _default_radius(entity_type: str) -> float:
    return {"player": 0.35, "pickup": 0.3, "key": 0.3, "door": 0.6,
            "enemy_patrol": 0.4, "projectile": 0.15,
            "hazard_zone": 0.8}.get(entity_type, 0.35)


# Objective descriptors are {"type": <factory>, ...args}. This registry is the
# whole vocabulary the LLM binds goals to, small on purpose, every entry is
# exactly checkable in code.

def _build_objective(desc: dict) -> Objective:
    kind = desc["type"]
    if kind == "has_item":
        return has_item(desc["item_id"])
    if kind == "reached_goal":
        return reached_goal()
    if kind == "survived_ticks":
        return survived_ticks(int(desc["ticks"]))
    if kind == "no_hazard_contact":
        return no_hazard_contact()
    if kind == "door_opened":
        return door_opened(desc["door_id"])
    if kind == "before_tick":
        return before_tick(_build_objective(desc["objective"]), int(desc["tick"]))
    if kind == "sequence":
        children = [_build_objective(c) for c in desc["objectives"]]
        return sequence(children, id=desc.get("id", "sequence"))
    raise ValueError(f"unknown objective type: {kind}")


OBJECTIVE_VOCABULARY = ["has_item", "reached_goal", "survived_ticks",
                        "no_hazard_contact", "door_opened", "before_tick",
                        "sequence"]
