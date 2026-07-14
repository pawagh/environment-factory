"""CLI for everything except the live demo (that's `python demo.py`).

    python harness.py generate "arena with cover and a patrolling enemy"
    python harness.py run --env <name> --policy scripted --record
    python harness.py curriculum "collect the objective" --count 20
    python harness.py batch --count 100 --policy scripted --record
    python harness.py coverage --budget 400
    python harness.py train-reward --runs runs/
    python harness.py export-3d --env <name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from harness import load_dotenv

load_dotenv()  # so `cp .env.example .env` + editing the key just works


def _load_spec(ref: str):
    from generator.spec import EnvironmentSpec
    candidates = [Path(ref), Path("examples") / f"{ref}.json",
                  Path("examples/archive") / f"{ref}.json"]
    for path in candidates:
        if path.exists() and path.suffix == ".json":
            return EnvironmentSpec.load(path)
    sys.exit(f"no environment named {ref!r} (looked in {[str(c) for c in candidates]})")


def _make_policy(name: str):
    if name == "scripted":
        from policy.scripted import ScriptedPolicy
        return ScriptedPolicy()
    if name == "llm":
        from policy.llm_policy import LLMPolicy
        return LLMPolicy()
    if name == "gi":
        from policy.gi_policy import GeneralIntuitionPolicy
        return GeneralIntuitionPolicy()
    sys.exit(f"unknown policy {name!r} (scripted | llm | gi)")


def cmd_generate(args) -> None:
    from generator.pipeline import GenerationPipeline
    from generator.validator import validate
    pipe = GenerationPipeline(model=args.model, use_cache=not args.no_cache)
    spec, report = pipe.generate(args.prompt, seed=args.seed)
    result = validate(spec)
    print(f"source: {report.source} (attempts={report.attempts}, "
          f"llm_calls={report.llm_calls})")
    print(f"spec:   {spec.name}  theme={spec.metadata.get('theme')}  "
          f"{len(spec.grid[0])}x{len(spec.grid)}")
    print(f"valid:  {result.ok}  oracle_solve_ticks={result.solve_ticks}")
    print(f"saved:  examples/{spec.name if args.no_cache else ''}"
          if args.no_cache else f"saved:  {pipe._cache_path(args.prompt)}")


def cmd_run(args) -> None:
    spec = _load_spec(args.env)
    policy = _make_policy(args.policy)
    if args.record:
        from harness.recorder import record_episode
        rec = record_episode(spec, policy, max_ticks=args.max_ticks,
                             policy_name=args.policy)
        r = rec.result
        print(f"recorded -> {rec.directory}")
    else:
        from harness.runner import run_episode
        r = run_episode(spec, policy, max_ticks=args.max_ticks)
    print(f"success={r.success} ticks={r.ticks} reward={r.total_reward:.1f}")
    for oid, tick in sorted(r.fired_at.items(), key=lambda kv: kv[1]):
        print(f"  tick {tick:4d}  {oid}")


def cmd_curriculum(args) -> None:
    from generator.archive import Archive
    archive = Archive.load("examples/archive")
    if len(archive.cells) < args.count:
        print(f"archive has {len(archive.cells)} cells; filling "
              f"(budget={args.budget}, zero API calls)...")
        archive.fill(budget=args.budget, seed=args.seed)
        archive.save("examples/archive")
    specs = archive.curriculum(args.count, curve=args.curve)
    out = Path("examples") / "curriculum"
    out.mkdir(parents=True, exist_ok=True)
    for i, spec in enumerate(specs):
        spec.save(out / f"{i:02d}_{spec.name}.json")
        print(f"{i:02d}  solve_ticks={spec.metadata['solve_ticks']:4d}  "
              f"theme={spec.metadata.get('theme', '?'):18s}  {spec.name}")
    print(f"{len(specs)} specs -> {out}/ (prompt noted: {args.prompt!r})")


def cmd_batch(args) -> None:
    from generator.archive import Archive
    from harness.recorder import record_episode
    from harness.runner import run_episode
    archive = Archive.load("examples/archive")
    if not archive.cells:
        archive.fill(budget=max(100, args.count * 3), seed=args.seed)
        archive.save("examples/archive")
    specs = [e.spec for e in archive.elites()]
    policy = _make_policy(args.policy)
    successes = 0
    for i in range(args.count):
        spec = specs[i % len(specs)]
        if args.record:
            r = record_episode(spec, policy, max_ticks=args.max_ticks,
                               policy_name=args.policy, make_gif=False).result
        else:
            r = run_episode(spec, policy, max_ticks=args.max_ticks)
        successes += r.success
        print(f"[{i+1}/{args.count}] {spec.name}: success={r.success} "
              f"ticks={r.ticks}")
    print(f"{successes}/{args.count} successful episodes")


def cmd_coverage(args) -> None:
    from generator.archive import Archive, plot_coverage, random_baseline
    archive = Archive()
    stats = archive.fill(budget=args.budget, seed=args.seed)
    base = random_baseline(budget=args.budget, seed=args.seed)
    archive.save("examples/archive")
    plot_coverage(archive, base, "examples/coverage.png")
    print(f"archive: {stats['cells_filled']} cells | random baseline: "
          f"{base['cells_filled']} cells | "
          f"{stats['cells_filled'] / max(1, base['cells_filled']):.2f}x")
    print("wrote examples/archive/ and examples/coverage.png")


def cmd_train_reward(args) -> None:
    from reward_model.train import train
    train(runs_dir=args.runs, epochs=args.epochs)


def cmd_export_3d(args) -> None:
    from export.scene3d import export_scene
    spec = _load_spec(args.env)
    out = export_scene(spec)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="text prompt -> validated environment")
    p.add_argument("prompt")
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("run", help="run a policy in an environment")
    p.add_argument("--env", required=True)
    p.add_argument("--policy", default="scripted")
    p.add_argument("--record", action="store_true")
    p.add_argument("--max-ticks", type=int, default=200)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("curriculum", help="diverse difficulty-ordered spec set")
    p.add_argument("prompt")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--curve", default="linear", choices=["linear", "flat"])
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_curriculum)

    p = sub.add_parser("batch", help="bulk episode generation (data factory)")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--policy", default="scripted")
    p.add_argument("--record", action="store_true")
    p.add_argument("--max-ticks", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("coverage", help="archive vs random coverage chart")
    p.add_argument("--budget", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_coverage)

    p = sub.add_parser("train-reward", help="train pixel reward model")
    p.add_argument("--runs", default="runs")
    p.add_argument("--epochs", type=int, default=12)
    p.set_defaults(func=cmd_train_reward)

    p = sub.add_parser("export-3d", help="EnvironmentSpec -> 3D scene")
    p.add_argument("--env", required=True)
    p.set_defaults(func=cmd_export_3d)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
