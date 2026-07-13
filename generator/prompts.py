"""Prompts for the staged generation pipeline.

One shared system prompt (marked for prompt caching — it is byte-identical
across all stages and all generations) plus small per-stage user messages.
The LLM only ever emits compact JSON plans; it never emits a tile grid.
"""

from __future__ import annotations

import json

SYSTEM_PROMPT = """\
You are the planning stage of a 2D game environment generator. You emit
compact JSON plans; deterministic Python code rasterizes them into tile
grids, resolves placements to coordinates, and validates everything with an
A* solvability check. You never output tile grids.

World model:
- Top-down 2D, tile grid, x grows right, y grows down. Sizes 10..28 per side.
- Tiles: floor, wall, hazard (damages on touch), goal_zone, cover (blocks
  movement and shots).
- Entities: player (exactly one), pickup, key, door (blocks until touched
  while holding its key), enemy_patrol (moves between waypoints; with
  fire_interval it shoots projectiles at the player), hazard_zone.
- Objectives are code-checked. Vocabulary (the ONLY valid types):
    {"type": "has_item", "item_id": <entity id>}
    {"type": "reached_goal"}                     # terminal: ends the episode
    {"type": "survived_ticks", "ticks": <int>}
    {"type": "no_hazard_contact"}                # invariant: never touch harm
    {"type": "door_opened", "door_id": <entity id>}
    {"type": "before_tick", "tick": <int or "auto">, "objective": <objective>}
    {"type": "sequence", "id": <str>, "objectives": [<objective>, ...]}
  "auto" time budgets are calibrated from an oracle dry-run — prefer "auto".

Design values: game-shaped, not maze-shaped — arenas with cover and patrol
routes, collect-under-time-pressure, hazard gauntlets, projectile dodging,
key/door gating. An environment should read as a playable moment, with one
clear challenge and honest counterplay.

Always answer with a single JSON object and nothing else."""


def semantic_parse_prompt(user_prompt: str) -> str:
    return f"""Stage 1 — semantic parse.

Designer request: "{user_prompt}"

Extract the intent as JSON:
{{
  "theme": <one of "arena"|"collect_rush"|"hazard_corridor"|"keydoor_gauntlet"|"dodge_room"|"custom">,
  "size_hint": <"small"|"medium"|"large">,
  "entities": [<entity kinds and counts the request implies, e.g. {{"kind": "enemy_patrol", "count": 2, "note": "patrolling the middle"}}>],
  "goals": [<plain-language goals in intended order>],
  "constraints": [<plain-language constraints, e.g. "never touch hazards">]
}}"""


def layout_prompt(semantic: dict, elite_context: str) -> str:
    return f"""Stage 2 — layout plan.

Parsed intent:
{json.dumps(semantic, indent=1)}
{elite_context}
Plan rooms and connections as JSON (code will rasterize; corridors are
1 tile wide and L-shaped between room centers):
{{
  "width": <int 10..28>, "height": <int 10..28>,
  "rooms": [{{"id": "r0", "x": <int>, "y": <int>, "w": <int>, "h": <int>}}, ...],
  "corridors": [["r0", "r1"], ...]
}}
Rules: rooms must fit inside the grid with a 1-tile wall border, must not
overlap, and every room must be reachable through corridors. A single big
room is correct for arena/dodge themes."""


def placement_prompt(semantic: dict, layout: dict) -> str:
    return f"""Stage 3 — entity placement.

Layout (already rasterized by code):
{json.dumps({k: layout[k] for k in ("width", "height", "rooms", "corridors")}, indent=1)}

Parsed intent:
{json.dumps(semantic, indent=1)}

Place entities by ROOM REFERENCE as JSON — code resolves exact coordinates
and rejects overlaps:
{{
  "placements": [
    {{"id": "player", "type": "player", "room": <room id>}},
    {{"id": <unique id>, "type": "pickup"|"key", "room": <room id>}},
    {{"id": <unique id>, "type": "door", "between": [<room id>, <room id>], "key_id": <key entity id>}},
    {{"id": <unique id>, "type": "enemy_patrol", "room": <room id>, "patrol": true|false, "fire_interval": <int ticks, omit for no shooting>}},
    {{"id": <unique id>, "type": "goal", "room": <room id>}},
    {{"id": <unique id>, "type": "hazard_patch", "room": <room id>, "count": <int tiles>}},
    {{"id": <unique id>, "type": "cover_patch", "room": <room id>, "count": <int tiles>}}
  ]
}}
Rules: exactly one player; doors only on corridors that exist; a door's key
must be reachable WITHOUT crossing that door; include a goal if any goal
mentions reaching/escaping/finishing."""


def objective_prompt(semantic: dict, entity_ids: list[str], has_goal: bool) -> str:
    return f"""Stage 4 — objective binding.

Goals from the designer: {json.dumps(semantic.get("goals", []))}
Constraints: {json.dumps(semantic.get("constraints", []))}
Entity ids that exist: {json.dumps(entity_ids)}
Goal zone tile exists: {has_goal}

Bind the goals to the objective vocabulary as JSON, referencing ONLY the
entity ids listed above:
{{"objectives": [<objective>, ...]}}

Guidance: key/door chains belong in a "sequence"; time pressure uses
before_tick with "auto"; "untouched"/"don't get hit" constraints bind to
no_hazard_contact; finish with reached_goal when a goal zone exists."""


def repair_context(attempt: int, errors: list[str]) -> str:
    return f"""
PREVIOUS ATTEMPT {attempt} FAILED VALIDATION:
{json.dumps(errors, indent=1)}
Fix these specific problems. Adjust the plan minimally — do not start over.
"""


def elite_context_block(summaries: list[dict]) -> str:
    if not summaries:
        return ""
    return ("\nValidated environments with similar intent, as style/scale "
            "reference (do not copy ids):\n"
            + json.dumps(summaries, indent=1) + "\n")


def summarize_spec_for_context(spec) -> dict:
    """Compact elite summary for few-shot context (In-context QD)."""
    from collections import Counter
    kinds = Counter(e["type"] for e in spec.entities)
    return {
        "theme": spec.metadata.get("theme", "custom"),
        "grid": f'{len(spec.grid[0])}x{len(spec.grid)}',
        "entities": dict(kinds),
        "objectives": [o.get("type") for o in spec.objectives],
        "oracle_solve_ticks": spec.metadata.get("solve_ticks"),
    }
