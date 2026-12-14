"""Explain why `best` is so much higher than `final` in the capacity runs.

Prints, for every run: the round and value of the maximum, the loss at that round
and at the end, the last-50 window, and how often the same round is the peak
across independent runs. Also dumps the last N rounds of accuracy so the
oscillation can be eyeballed.

Usage::

    PYTHONPATH=. python tools/analyze_best_vs_final.py label=run_dir [...]
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np


def load(run_dir):
    rounds, acc, loss = [], [], []
    with open(os.path.join(run_dir, "server_test.csv"), newline="") as handle:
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


def main(argv):
    specs = []
    for item in argv[1:]:
        label, _, path = item.partition("=")
        specs.append((label, path))
    if not specs:
        raise SystemExit("no runs given")

    print(f"{'run':<14s} {'peak r':>7s} {'acc':>7s} {'loss':>6s} | "
          f"{'final':>7s} {'loss':>6s} | {'last50':>7s} {'std':>5s} | {'peak-last50':>11s}")
    peaks = {}
    data = {}
    for label, path in specs:
        rounds, acc, loss = load(path)
        data[label] = (rounds, acc, loss)
        i = int(np.argmax(acc))
        peaks[label] = rounds[i]
        tail = acc[-50:]
        print(
            f"{label:<14s} {rounds[i]:>7d} {acc[i] * 100:>6.2f}% {loss[i]:>6.3f} | "
            f"{acc[-1] * 100:>6.2f}% {loss[-1]:>6.3f} | {tail.mean() * 100:>6.2f}% "
            f"{tail.std() * 100:>4.2f} | {(acc[i] - tail.mean()) * 100:>+10.2f}pp"
        )

    print("\npeak round per run:", ", ".join(f"{k}=r{v}" for k, v in peaks.items()))
    values = list(peaks.values())
    print(f"same peak round for {sum(v == values[0] for v in values)}/{len(values)} runs")

    # is the swing driven by the shared client-draw sequence? correlate the
    # round-to-round accuracy residuals of runs that share seed 77.
    labels = list(data)
    if len(labels) >= 2:
        base_r, base_a, _ = data[labels[0]]
        print("\npairwise correlation of round-level accuracy (same rounds):")
        for other in labels[1:]:
            r2, a2, _ = data[other]
            common = np.intersect1d(base_r, r2)
            if common.size < 50:
                continue
            x = base_a[np.isin(base_r, common)]
            y = a2[np.isin(r2, common)]
            print(f"  {labels[0]} vs {other}: r={np.corrcoef(x, y)[0, 1]:+.3f} over {common.size} rounds")

    # where does the last 150 rounds' mean sit relative to the peak
    print("\nmean accuracy per 25-round bucket over the last 150 rounds:")
    header = "run".ljust(14) + "".join(f"{b:>8s}" for b in ("-150", "-125", "-100", "-75", "-50", "-25", "end"))
    print(header)
    for label, (rounds, acc, _) in data.items():
        buckets = []
        for start in range(len(acc) - 150, len(acc), 25):
            seg = acc[start:start + 25]
            buckets.append(f"{seg.mean() * 100:>7.2f}%")
        print(label.ljust(14) + "".join(buckets))


if __name__ == "__main__":
    main(sys.argv)
