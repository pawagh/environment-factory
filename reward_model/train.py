"""Reward-model bridge: code-defined truth -> pixel-based reward model.

Kept at toy scale on purpose; it demonstrates the pipeline rather than a
production model. It answers one question: can a small CNN recover the programmatic objective
signal from the rendered frames alone? If yes (even imperfectly), the
harness's code-ground-truth can supervise a pixel reward model at scale.

Targets are a fixed 6-channel vector with the SAME semantics in every
environment, derived from each spec's typed objectives:

    0 goal_reached   reached_goal objectives all true (1 if none exist)
    1 items_done     has_item objectives all true       (1 if none)
    2 chain_done     sequence/door objectives all true  (1 if none)
    3 hazard_clean   no_hazard_contact currently holds  (1 if none)
    4 timers_met     before_tick objectives all true    (1 if none)
    5 progress       mean over all objective bits

Universal channels are what make held-out-environment evaluation
meaningful, per-env objective slots would change meaning between
environments and reduce "generalization" to slot-order luck.

Training data comes from the scripted oracle with epsilon-noise (zero API
cost); noise diversifies trajectories and produces failure labels, so
channels like hazard_clean are not constantly 1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CHANNELS = ["goal_reached", "items_done", "chain_done", "hazard_clean",
            "timers_met", "progress"]
IMAGE_SIZE = 96   # one tile of a 24-tile map is ~4px; at 64px the
                  # player was ~2px and goal contact was nearly sub-pixel
HOLDOUT_FRACTION = 0.2


# ---------------------------------------------------------------- targets ----

def objective_groups(objectives: list[dict]) -> dict[str, list[str]]:
    """Map objective descriptors to universal channels by TYPE, mirroring
    the id scheme in engine.objectives / generator.spec."""
    groups: dict[str, list[str]] = {c: [] for c in CHANNELS[:5]}

    def walk(o: dict, id_suffix: str = "") -> None:
        kind = o["type"]
        if kind == "reached_goal":
            groups["goal_reached"].append("reached_goal" + id_suffix)
        elif kind == "has_item":
            groups["items_done"].append(f"has_{o['item_id']}" + id_suffix)
        elif kind == "door_opened":
            groups["chain_done"].append(f"opened_{o['door_id']}" + id_suffix)
        elif kind == "sequence":
            groups["chain_done"].append(o.get("id", "sequence"))
        elif kind == "no_hazard_contact":
            groups["hazard_clean"].append("no_hazard_contact")
        elif kind == "survived_ticks":
            groups["timers_met"].append(f"survived_{o['ticks']}")
        elif kind == "before_tick":
            inner = dict(o["objective"])
            inner_ids = objective_groups([inner])
            inner_id = next(v[0] for v in inner_ids.values() if v)
            groups["timers_met"].append(f"{inner_id}_before_{o['tick']}")

    for o in objectives:
        walk(o)
    return groups


def channel_vector(progress: dict[str, bool], groups: dict[str, list[str]]) -> np.ndarray:
    values = []
    for channel in CHANNELS[:5]:
        ids = groups[channel]
        values.append(1.0 if not ids else
                      float(all(progress.get(i, False) for i in ids)))
    values.append(float(np.mean([float(v) for v in progress.values()]))
                  if progress else 1.0)
    return np.array(values, dtype=np.float32)


# ---------------------------------------------------------------- dataset ----

def load_episode(run_dir: Path):
    """(frames uint8 (N,64,64,3), targets float32 (N,6)) for one episode."""
    from PIL import Image
    spec = json.loads((run_dir / "spec.json").read_text())
    groups = objective_groups(spec["objectives"])
    rewards = [json.loads(l) for l in
               (run_dir / "rewards.jsonl").read_text().splitlines()]
    frames, targets = [], []
    for r in rewards:
        frame_path = run_dir / "frames" / f"{r['tick']:04d}.png"
        if not frame_path.exists():
            continue
        img = Image.open(frame_path).resize((IMAGE_SIZE, IMAGE_SIZE))
        frames.append(np.asarray(img, dtype=np.uint8))
        targets.append(channel_vector(r["objectives"], groups))
    return np.stack(frames), np.stack(targets)


def load_dataset(runs_dir: str | Path):
    """Split by EPISODE DIRECTORY (each dir is one environment), so held-out
    episodes are unseen environments, not unseen frames of seen ones.
    The holdout is stratified by theme: a random split can leave a channel
    constant on the test set (e.g. no key/door envs drawn -> chain_done
    is identically 1 and its correlation is undefined)."""
    run_dirs = sorted(p for p in Path(runs_dir).iterdir()
                      if (p / "rewards.jsonl").exists()
                      and (p / "frames").is_dir())
    if len(run_dirs) < 5:
        raise SystemExit(
            f"only {len(run_dirs)} recorded episodes in {runs_dir}; "
            "run `python harness.py train-reward` (auto-generates data) or "
            "`python harness.py batch --count 60 --record` first")

    by_theme: dict[str, list[Path]] = {}
    for d in run_dirs:
        spec = json.loads((d / "spec.json").read_text())
        by_theme.setdefault(spec["metadata"].get("theme", "custom"), []).append(d)

    rng = np.random.default_rng(0)
    holdout: set[Path] = set()
    for dirs in by_theme.values():
        k = max(1, int(len(dirs) * HOLDOUT_FRACTION))
        for i in rng.choice(len(dirs), size=k, replace=False):
            holdout.add(dirs[int(i)])

    train, test = [], []
    for d in run_dirs:
        (test if d in holdout else train).append(load_episode(d))
    return train, test, sorted(d.name for d in holdout)


# ------------------------------------------------------------- generation ----

class EpsilonNoisyPolicy:
    """Scripted oracle with epsilon-random actions: diversifies trajectories
    and produces genuine failure labels. Lives here (not policy/) because it
    is a data-generation utility rather than a baseline."""

    def __init__(self, epsilon: float = 0.15, seed: int = 0):
        from policy.scripted import ScriptedPolicy
        self.base = ScriptedPolicy()
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.base.reset()

    def act(self, frame, info=None):
        from engine.actions import Action
        if self.rng.random() < self.epsilon:
            return Action(
                forward=float(self.rng.random() < 0.5),
                left=float(self.rng.random() < 0.3),
                right=float(self.rng.random() < 0.3),
                mouse_dx=float(self.rng.uniform(-0.5, 0.5)),
            )
        return self.base.act(frame, info)


def ensure_dataset(runs_dir: str | Path, min_episodes: int = 90) -> None:
    """Generate recorded episodes from archive specs if runs/ is thin.

    Seeds are offset by the existing episode count, reusing seeds across
    top-up calls silently duplicates (spec, seed) trajectories, and a
    duplicate on both sides of the train/test split is leakage. Every
    third episode runs at high noise so failure labels (hazard contact,
    missed timers) actually occur in the data."""
    runs_dir = Path(runs_dir)
    existing = [p for p in runs_dir.iterdir()
                if (p / "rewards.jsonl").exists()] if runs_dir.exists() else []
    missing = min_episodes - len(existing)
    if missing <= 0:
        return
    from generator.archive import Archive
    from harness.recorder import record_episode
    archive = Archive.load("examples/archive")
    if not archive.cells:
        archive.fill(budget=200, seed=1)
        archive.save("examples/archive")
    specs = [e.spec for e in archive.elites()]
    print(f"recording {missing} episodes for the reward-model dataset "
          f"(scripted oracle + noise, zero API calls)...")
    for i in range(missing):
        seed = 1000 + len(existing) + i
        epsilon = 0.5 if seed % 3 == 0 else 0.15
        spec = specs[seed % len(specs)]
        policy = EpsilonNoisyPolicy(epsilon=epsilon, seed=seed)
        record_episode(spec, policy, out_root=runs_dir, make_gif=False,
                       policy_name=f"scripted_eps{epsilon}_seed{seed}")


# ---------------------------------------------------------------- training ----

def build_model():
    import torch.nn as nn
    return nn.Sequential(                       # (B, 3, 64, 64)
        nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(64, len(CHANNELS)), nn.Sigmoid(),
    )


def _to_tensors(episodes):
    import torch
    X = np.concatenate([f for f, _ in episodes]).astype(np.float32) / 255.0
    Y = np.concatenate([t for _, t in episodes])
    return (torch.from_numpy(X).permute(0, 3, 1, 2), torch.from_numpy(Y))


def train(runs_dir: str | Path = "runs", epochs: int = 12,
          out_path: str | Path = "reward_model/model.pt") -> dict:
    import torch
    torch.manual_seed(0)

    ensure_dataset(runs_dir)
    train_eps, test_eps, holdout_names = load_dataset(runs_dir)
    X, Y = _to_tensors(train_eps)
    print(f"train: {X.shape[0]} frames from {len(train_eps)} episodes | "
          f"held out: {len(test_eps)} episodes ({len(holdout_names)} envs)")

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCELoss()
    batch = 256

    for epoch in range(epochs):
        perm = torch.randperm(X.shape[0])
        total = 0.0
        model.train()
        for i in range(0, X.shape[0], batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), Y[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f"epoch {epoch + 1:2d}/{epochs}  bce={total / X.shape[0]:.4f}")

    torch.save(model.state_dict(), out_path)
    print(f"saved {out_path}")

    from .evaluate import evaluate
    metrics = evaluate(model, test_eps, out_png="reward_model/correlation.png")
    return metrics
