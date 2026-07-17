# Infinite Environment Generation via an Agent Harness

This harness generates infinite 2D game environments from text, navigates them with an LLM policy, and exports action-labeled trajectories with programmatic ground-truth rewards.

It is built around a `Policy` interface that matches GI's internal model's signature: RGB frames in, six-DOF actions out ([policy/base.py](policy/base.py)). The vision policy drops into [policy/gi_policy.py](policy/gi_policy.py) with no harness changes, since the environments already render 256×256 RGB frames at 20fps regardless of which policy consumes them.

A 3D scene exporter is included to show the environment spec is engine-agnostic. It is un-navigated, because navigating it requires your policy.

![demo](examples/demo.gif)

*Live demo: environment left; the LLM policy's streaming reasoning (`claude-haiku-4-5` here, you can see the loop-detection nudge firing), objective checklist, and state right. The world above was reshaped mid-run by typing `make it harder` and `add a patrolling enemy`, with each edit re-validated for A\*-solvability before it replaced the world. Without an API key the demo falls back to the scripted oracle.*

## 30-second overview

```
 text prompt ──► generator (LLM plans, code renders) ──► EnvironmentSpec (JSON)
                        │                                     │
        MAP-Elites archive over behavioral                    ├──► 2D engine (20fps)
        descriptors: only new niches accepted                 │    ├─ render_rgb ─ 256×256×3 ─► Policy.act() ─► Action(6-DOF)
        A* oracle certifies solvability                       │    ├─ objectives: Python callables (ground truth)
        (zero API calls)                                      │    └─ recorder ─► frames/ + actions.jsonl + rewards.jsonl + gif
                                                              └──► 3D exporter (three.js + raycast preview)
                                                                       │
                                         reward model: pixels ─► objective vector (the code-truth → pixel-reward bridge)
```

- **A data factory:** Every episode emits frames, six-DOF action labels, and per-tick reward from code-defined objectives, which is the training format for a vision-based action model.
- **The LLM plans, while the code renders.** Staged generation (semantic parse → layout graph → procedural rasterization → placement → objective binding) with schema, spatial, and A\*-solvability validation between stages. Validator errors feed back for repair (max 3), then a procedural generator takes over.
- **Diversity is measured:** A MAP-Elites archive over six behavioral descriptors accepts only environments that fill new niches: **56 distinct behavioral cells vs 23 for random sampling at the same 400-attempt budget (2.4×)**.

## Run it

```bash
pip install -r requirements.txt # Python 3.10+
cp .env.example .env            # add ANTHROPIC_API_KEY (optional, see below)
python demo.py                  # the 90-second demo
python -m pytest tests/         # 70 tests, no API key needed
```

Everything degrades gracefully without an API key: the demo runs the scripted A\* oracle, refinement uses keyword mutations, and all committed artifacts (environments, runs, charts) were producible key-free. The key enables the LLM policy's live reasoning and free-text environment generation.

```bash
python harness.py generate "arena with cover and a patrolling enemy"
python harness.py run --env <name> --policy scripted --record
python harness.py curriculum "collect the objective" --count 20
python harness.py batch --count 100 --policy scripted --record   # bulk data
python harness.py coverage --budget 400                          # archive vs random
python harness.py train-reward --runs runs/
python harness.py export-3d --env <name>
```

Pre-generated environments: [examples/archive/](examples/archive/) (56 validated specs) and [examples/curriculum/](examples/curriculum/). Pre-recorded episodes with GIFs: [runs/](runs/).

## Why staged generation

Asking an LLM to emit a raw tile grid in one shot produces spatially incoherent output, like corridors that connect nothing, entities in walls. Here the LLM only emits compact JSON plans (intent, room graph, room-referenced placements, objective bindings) and deterministic Python rasterizes and validates them, including running an A\* oracle through every candidate. "Valid" therefore means *provably completable within a 200-tick episode*, with a difficulty floor that also rejects trivial layouts.

Measured on 10 diverse prompts with `claude-haiku-4-5`: 8/10 generate LLM-sourced environments within the 3-attempt repair budget, the other 2 fall back procedurally, and 10/10 end valid, meaning generation never hard-fails. This mirrors current practice: iterative LLM generation against programmatic validators with deterministic-agent playtesting (Agentic PCG 2026), and foundation models emitting executable environment code rather than content (DiCode 2026, OMNI-EPIC 2024).

## Diversity: the archive

Any generator can produce endless environments; the number that matters is how many of them are meaningfully different. Each validated spec maps to six behavioral descriptors (oracle solve time, objective chain depth, threat density, hazard coverage, open-space ratio, required interactions). A MAP-Elites-style archive accepts a spec only if it lands in an unfilled cell of that space, and new candidates are made by mutating existing elites (ACCEL-style edits: add a turret, tighten a timer, flood a patch). All of this runs with zero API calls.

![coverage](examples/coverage.png)

Same budget with 400 attempts: archive-targeted generation fills **56** distinct behavioral cells, random sampling fills **23** and saturates. Elites also serve as few-shot context for the LLM pipeline (In-context QD).

## Verifiable objectives

Objectives are composable Python callables over the world snapshot, so no VLM ever judges pixels:

```python
sequence([has_item("key_0"), door_opened("door_0")])   # ordered chain: exact
before_tick(has_item("gem_2"), 140)                    # time pressure: exact tick
no_hazard_contact()                                    # invariant: every tick
```

Code can tell you *which tick* the key was collected, whether the agent ever grazed a hazard, and whether sub-goals completed in order. Pixels can't do this reliably, which is why the reward-model bridge below is interesting. Time budgets are calibrated by an oracle dry-run rather than hand-tuned (`"tick": "auto"` → measured solve time × slack).

## Trajectory export format

```
runs/<env_name>_<timestamp>/
├── frames/0000.png …            # 256×256 RGB, exactly what a vision policy sees
├── actions.jsonl                # {"tick":0,"action":[1,0,0,0,0.05,0.0]}
├── rewards.jsonl                # {"tick":0,"objectives":{"has_gem_0":false,...},"reward":0.0}
├── spec.json                    # the EnvironmentSpec that generated this episode
├── meta.json                    # prompt, seed, policy, success, steps, wall_time
└── episode.gif                  # rendered replay
```

The alignment contract is tested: frame *t* is the observation action *t* was chosen from; rewards at *t* reflect the world after it. The same seed and policy produce byte-identical recordings, and the test suite checks that property directly.

## Reward model bridge

Can a network recover the code-defined objective signal from pixels alone? A small CNN (4 conv layers, 96×96 input, ~48k params) is trained on scripted-oracle episodes (zero API cost) to predict a six-channel objective vector with fixed cross-environment semantics, and evaluated on **held-out environments** it never saw.

![correlation](reward_model/correlation.png)

Trained on 75 episodes (~11.3k frames) across 52 environments, evaluated on 15 held-out episodes spanning 12 environments it never saw: **mean per-channel r = 0.50**. Per channel: `chain_done` 0.90, `timers_met` 0.89, `items_done` 0.62, `progress` 0.56. Two channels failed: `goal_reached` 0.01 (the goal objective is terminal, so contact truncates the episode and each success contributes exactly one positive frame) and `hazard_clean` 0.03 (a momentary hazard graze permanently flips a label that later frames carry no pixel evidence of; recovering it would take temporal context rather than single frames).

What this supports is the pipeline itself: code-defined truth can supervise a pixel-based reward model, since visually persistent objective state is recoverable from pixels on unseen environments, and both failure modes trace back to label structure rather than to the pipeline. Nobody should read this as a 48k-parameter model being production-ready. (The concatenated all-channel r is 0.89, but that number is inflated by cross-channel variance; the per-channel mean is the number to trust.)

## The 3D boundary

The generator is engine-agnostic: the same `EnvironmentSpec` emits a three.js scene ([export/scene3d.py](export/scene3d.py)), with walls extruded, entities as primitives, a first-person camera at the player spawn, and a preview frame rendered by a built-in software raycaster:

![preview](export/preview_3d.png)

It is deliberately un-navigated. Navigating it requires a vision-based policy, which is the `GeneralIntuitionPolicy` socket in [policy/gi_policy.py](policy/gi_policy.py). This is the frame your model would observe.

## Design rationale

The generator follows the current (2025–26) pattern for LLM-driven environment creation: the LLM writes structured plans and code renders them, with programmatic validation (including dynamic solvability checks by a deterministic A\* agent) between every stage ([Agentic PCG, 2026](https://zehua-jiang.github.io/AgenticPCG/); [DiCode, Feb 2026](https://arxiv.org/abs/2602.08194); [OMNI-EPIC, 2024](https://arxiv.org/abs/2405.15568)). Diversity is enforced with a MAP-Elites archive over behavioral descriptors ([Mouret & Clune, 2015](https://arxiv.org/abs/1504.04909)), with coverage reported directly, and archive elites feed back into generation prompts as context ([In-context QD, 2024](https://arxiv.org/abs/2404.15794)). Curricula are selected for coverage and filtered by a solvable-but-nontrivial floor rather than a pure difficulty ramp, following the finding that tasks an agent *sometimes but not always* solves beat regret proxies and difficulty ramps for curriculum discovery ([Rutherford et al., NeurIPS 2024](https://arxiv.org/abs/2408.15099)). True learnability selection needs the student policy's success rate. That student is your model, so every spec ships with oracle difficulty and descriptors for selection to run on your side.

## Open questions

1. Episodes are 200 ticks at 20fps because that matched MIRA's frame rate and kept validation cheap. What horizon does your training actually want, and would you rather have more short episodes or fewer long ones from a generator like this?
2. The recorder can produce failure-rich trajectories on demand (noisy oracle, tightened timers). What success/failure mix is most useful for training: the natural distribution, or deliberately balanced?
3. The archive's descriptors are hand-picked. Would descriptors learned from your policy's embeddings (behavioral distance in *its* representation space) fill niches that matter more for transfer?
4. The 3D exporter preserves layout semantics but not physics. What's the minimum 3D fidelity at which 2D-trained curricula still transfer?

