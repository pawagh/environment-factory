"""Held-out evaluation: predicted-from-pixels vs ground-truth-from-code.

Held-out means entire unseen environments; no frames from training
environments appear in the test set.
Reports per-channel Pearson r and the overall coefficient, and writes
correlation.png. Whatever the number is, it gets reported as-is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .train import CHANNELS, _to_tensors


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")   # constant channel: correlation undefined
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(model, test_episodes, out_png: str | Path | None = None) -> dict:
    import torch
    X, Y = _to_tensors(test_episodes)
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, X.shape[0], 512):
            preds.append(model(X[i:i + 512]))
        P = torch.cat(preds).numpy()
    Y = Y.numpy()

    per_channel = {c: pearson(P[:, i], Y[:, i]) for i, c in enumerate(CHANNELS)}
    valid = [v for v in per_channel.values() if not np.isnan(v)]
    overall = pearson(P.ravel(), Y.ravel())

    print(f"\nheld-out frames: {X.shape[0]}")
    for c, r in per_channel.items():
        note = "  (constant on held-out set)" if np.isnan(r) else ""
        print(f"  r[{c:12s}] = {r:.3f}{note}" if not np.isnan(r)
              else f"  r[{c:12s}] =   nan{note}")
    print(f"  overall r = {overall:.3f}   mean channel r = {np.mean(valid):.3f}")

    if out_png is not None:
        _plot(P, Y, per_channel, overall, out_png)
        print(f"wrote {out_png}")

    return {"per_channel": per_channel, "overall": overall,
            "mean_channel": float(np.mean(valid)), "n_frames": int(X.shape[0])}


def _plot(P: np.ndarray, Y: np.ndarray, per_channel: dict, overall: float,
          out_png: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for i, (c, ax) in enumerate(zip(CHANNELS, axes.ravel())):
        # jitter binary ground truth so point density is visible
        jitter = np.random.default_rng(0).normal(0, 0.02, len(Y))
        ax.scatter(Y[:, i] + jitter, P[:, i], s=3, alpha=0.25,
                   color="#2a6fdb", edgecolors="none")
        r = per_channel[c]
        label = "n/a (constant)" if np.isnan(r) else f"r = {r:.3f}"
        ax.set_title(f"{c}  ({label})", fontsize=10)
        ax.set_xlabel("ground truth (code)")
        ax.set_ylabel("predicted (pixels)")
        ax.set_xlim(-0.15, 1.15)
        ax.set_ylim(-0.05, 1.05)
    valid = [v for v in per_channel.values() if not np.isnan(v)]
    fig.suptitle(f"Pixel reward model on held-out environments, "
                 f"mean per-channel r = {np.mean(valid):.2f} "
                 f"(concatenated r = {overall:.2f}, inflated by cross-channel "
                 f"variance)", fontsize=12)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
