"""Compare several official-protocol runs on one accuracy/loss figure.

Usage::

    PYTHONPATH=. python tools/compare_runs.py out.png label=run_dir [label=run_dir ...]

Each ``run_dir`` is the per-run folder that contains ``server_test.csv``.
Prints a table with the final value, the mean/std over the last 50 rounds and
the best value, because with 10 clients per round the single last round is noisy.
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def load(path):
    rounds, acc, loss = [], [], []
    with open(os.path.join(path, "server_test.csv"), newline="") as handle:
        for row in csv.DictReader(handle):
            if row["phase"] == "init":
                continue
            rounds.append(int(row["round"]))
            acc.append(float(row["test_accuracy"]))
            loss.append(float(row["test_loss"]))
    order = np.argsort(rounds)
    return (
        np.asarray(rounds)[order],
        np.asarray(acc)[order],
        np.asarray(loss)[order],
    )


def smooth(y, k=25):
    if len(y) < k:
        return y
    kernel = np.ones(k) / k
    return np.convolve(y, kernel, mode="valid")


def main(argv):
    out = argv[1] if len(argv) > 1 else "compare.png"
    specs = []
    for item in argv[2:]:
        label, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"bad spec {item!r}, expected label=run_dir")
        specs.append((label, path))
    if not specs:
        raise SystemExit("no runs given")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    rows = []
    for idx, (label, path) in enumerate(specs):
        rounds, acc, loss = load(path)
        color = COLORS[idx % len(COLORS)]
        axes[0].plot(rounds, acc, color=color, lw=0.8, alpha=0.35)
        if len(acc) > 25:
            axes[0].plot(rounds[24:], smooth(acc, 25), color=color, lw=1.8, label=label)
        else:
            axes[0].plot(rounds, acc, color=color, lw=1.8, label=label)
        axes[1].plot(rounds, loss, color=color, lw=1.0, alpha=0.8, label=label)
        tail = acc[-50:] if len(acc) >= 50 else acc
        rows.append(
            (
                label,
                len(rounds),
                acc[-1],
                tail.mean(),
                tail.std(),
                acc.max(),
                rounds[int(np.argmax(acc))],
            )
        )

    axes[0].set_xlabel("Communication round")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Official 10k test accuracy (thin = per round, thick = 25-round mean)")
    axes[0].grid(alpha=0.3, ls="--")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_xlabel("Communication round")
    axes[1].set_ylabel("Test loss")
    axes[1].set_title("Official 10k test loss")
    axes[1].grid(alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"figure -> {out}")

    print(f"{'run':<34s} {'rounds':>6s} {'final':>7s} {'last50':>8s} {'std':>6s} {'best':>7s} {'@r':>5s}")
    for label, n, final, mean50, std50, best, best_round in rows:
        print(
            f"{label:<34s} {n:>6d} {final * 100:>6.2f}% {mean50 * 100:>7.2f}% "
            f"{std50 * 100:>5.2f} {best * 100:>6.2f}% {best_round:>5d}"
        )


if __name__ == "__main__":
    main(sys.argv)
