# Infinite Environment Generation via an Agent Harness

This harness generates infinite 2D game environments from text, navigates them with an LLM policy, and exports action-labeled trajectories with programmatic ground-truth rewards.

It is built around a `Policy` interface that matches your internal model's signature — RGB frames in, six-DOF actions out ([policy/base.py](policy/base.py)). Your vision policy drops into [policy/gi_policy.py](policy/gi_policy.py) with no harness changes; environments already render 256×256 RGB frames at 20fps regardless of which policy consumes them.

A 3D scene exporter is included to show the environment spec is engine-agnostic. It is deliberately un-navigated, because navigating it requires your policy.

Run the demo:

```bash
pip install -r requirements.txt && python demo.py
```

<!-- demo GIF goes here after Phase 7 -->

## 30-second overview

```
 text prompt ──► generator (LLM plans, code renders) ──► EnvironmentSpec (JSON)
                                                              │
                              ┌───────────────────────────────┤
                              ▼                               ▼
                     2D engine (20fps)                 3D exporter (.tscn / three.js)
                     ├─ render_rgb ── 256×256×3 ──► Policy.act() ──► Action(6-DOF)
                     ├─ objectives: Python callables over world state (ground truth)
                     └─ recorder ──► frames/ + actions.jsonl + rewards.jsonl + episode.gif
                                                              │
                                                              ▼
                                         reward model: pixels ──► objective vector
```

- **Environments are a data factory, not a game.** Every episode emits frames, six-DOF action labels, and per-tick reward from code-defined objectives — the training format for a vision-based action model.
- **The LLM plans, code renders.** Generation is staged (semantic parse → layout graph → procedural grid realization → entity placement → objective binding) with validation and A* solvability checks between stages, and a pure-procedural fallback so generation never hard-fails.
- **Objectives are Python callables over world state** — never VLM checks on pixels. That is the ground-truth reward signal a pixel-based reward model can be trained against.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # add your ANTHROPIC_API_KEY
python demo.py                  # live demo: agent + reasoning + objectives
```

CLI:

```bash
python harness.py generate "arena with cover and a patrolling enemy"
python harness.py run --env <name> --policy llm --record
python harness.py curriculum "collect the objective" --count 20 --curve linear
python harness.py batch --count 100 --policy scripted --record   # bulk data generation
python harness.py train-reward --runs runs/
python harness.py export-3d --env <name>
```

Tests (no API key needed):

```bash
python -m pytest tests/
```

Pre-generated environments live in [examples/](examples/) and pre-recorded episodes with GIFs in [runs/](runs/), so everything is evaluable without an API key.

## Why staged generation

Asking an LLM to emit a raw 20×20 tile grid in one shot produces spatially incoherent output — corridors that connect nothing, entities inside walls. Instead the LLM does what it's good at (semantic parsing, layout topology, objective binding as structured JSON) and Python does what it's good at (rasterizing a layout graph into a coherent tile grid, resolving placements to coordinates, validating). Every stage is schema-validated; solvability is proven by running an A* scripted policy headless before an environment is accepted. Failures feed back to the LLM for repair (max 3 attempts), then fall back to a pure procedural generator — generation never hard-fails.

## Verifiable objectives

Objectives are composable Python callables over the world snapshot:

```python
sequence([
    has_item("key_1"),                    # inventory check — exact
    entity_destroyed("door_1"),           # entity state — exact
    before_tick(reached_goal(), 400),     # temporal logic — exact
])
```

Each of these is checkable in one line of code against ground-truth state. A VLM judging pixels cannot reliably tell you *which tick* the key was picked up, whether the agent ever grazed a hazard, or whether sub-goals completed in order — code can, exactly, every tick.

## Trajectory export format

Every recorded episode writes:

```
runs/<env_name>_<timestamp>/
├── frames/0000.png … 0199.png   # 256×256 RGB — exactly what a vision policy sees
├── actions.jsonl                # {"tick":0,"action":[1,0,0,0,0.05,0.0]}
├── rewards.jsonl                # {"tick":0,"objectives":{"has_key":false,...},"reward":0.0}
├── spec.json                    # the EnvironmentSpec that generated this episode
├── meta.json                    # {prompt, seed, policy, success, steps, wall_time}
└── episode.gif                  # rendered replay
```

This is action-labeled trajectory data with per-tick ground-truth reward — the format a vision-in/actions-out model trains on.

## Reward model bridge

<!-- filled in at Phase 5: correlation chart + honest number -->

## The 3D boundary

The generator is engine-agnostic. The same `EnvironmentSpec` that produces the 2D environment emits a 3D scene ([export/scene3d.py](export/scene3d.py)) — walls extruded, entities placed as primitives, a first-person camera at the player spawn. It is deliberately un-navigated: navigating it requires a vision-based policy, which is precisely the `GeneralIntuitionPolicy` socket in [policy/gi_policy.py](policy/gi_policy.py). The exported preview frame is what your model would observe.

## Open questions

1. What curriculum shape actually helps a vision policy generalize — monotonic difficulty, or interleaved easy/hard with domain randomization on colors and layouts?
2. The scripted A* policy gives a solvability *ceiling*; should generated environments also be filtered by a *difficulty floor* (e.g. reject maps A* solves in <20 ticks)?
3. How much does the reward-model transfer degrade when the 3D renderer replaces the 2D one — is the code-truth → pixel-reward pipeline renderer-invariant?
4. Is 20fps/200-tick episodes the right granularity for your action model, or do you subsample?
