"""Build the paired FedAvg vs WM+FedAvg result table and curves.

Reads ``0_rounds.csv`` from every ``results/cifar10_moe_wm/{alg}_seed-{s}_T-{T}``
attempt directory, then writes

* ``pairs_seed{S}.csv``      - round-by-round comparison for one seed
* ``summary_pairs.csv``      - the table requested in the task
* ``figure_wm_fl.png/.pdf``  - test accuracy vs round, one panel per seed
* ``summary_pairs.json``     - same numbers, machine readable

The primary metric is the last-round global test accuracy; the mean of the last
10 rounds is the secondary metric.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [("fedavg", "FedAvg", "#1f77b4", "-"), ("wmed", "WM + FedAvg", "#d62728", (0, (4, 2)))]
C_WM = "#d62728"


def find_attempt(root, alg, seed, rounds):
    pattern = os.path.join(root, f"{alg}_seed-{seed}_T-{rounds}", "attempt_*")
    dirs = sorted(glob.glob(pattern))
    if not dirs:
        return None
    return dirs[-1]


def find_csv(attempt):
    hits = glob.glob(os.path.join(attempt, "results", "debug", "*", "0_rounds.csv"))
    return hits[0] if hits else None


def read_rounds(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "round": int(row["round"]),
                    "test_loss": float(row["test_loss"]),
                    "test_acc": float(row["test_acc"]),
                    "aggregate_time_s": float(row["aggregate_time_s"]),
                    "wm_match_time_s": (
                        float(row["wm_match_time_s"]) if row["wm_match_time_s"] else None
                    ),
                    "wm_expert_nonid_frac": (
                        float(row["wm_expert_nonid_frac"])
                        if row["wm_expert_nonid_frac"]
                        else None
                    ),
                    "wm_hidden_expert_nonid_frac": (
                        float(row["wm_hidden_expert_nonid_frac"])
                        if row["wm_hidden_expert_nonid_frac"]
                        else None
                    ),
                    "wm_hidden_unit_moved_frac": (
                        float(row["wm_hidden_unit_moved_frac"])
                        if row["wm_hidden_unit_moved_frac"]
                        else None
                    ),
                    "wm_hungarian_solves": (
                        int(row["wm_hungarian_solves"]) if row["wm_hungarian_solves"] else None
                    ),
                }
            )
    return rows


def tail_mean(rows, key, n=10):
    vals = [r[key] for r in rows[-n:]]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/data1/hmw/fl_wm_runs")
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--seeds", type=str, default="0,20,40")
    parser.add_argument("--out", type=str, default="/data1/hmw/fl_wm_runs/analysis")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    summary_rows, json_rows = [], []

    fig, axes = plt.subplots(3, len(seeds), figsize=(5.2 * len(seeds), 9.4), squeeze=False)

    for idx, seed in enumerate(seeds):
        data = {}
        for alg, label, color, style in ARMS:
            attempt = find_attempt(args.root, alg, seed, args.rounds)
            if attempt is None:
                continue
            path = find_csv(attempt)
            if path is None:
                continue
            data[alg] = (label, color, style, attempt, read_rounds(path))

        if "fedavg" not in data or "wmed" not in data:
            print(f"[seed {seed}] incomplete: found {sorted(data)}", flush=True)
            continue

        # round-by-round comparison, aligned on the intersection of rounds
        fa = {r["round"]: r for r in data["fedavg"][4]}
        wm = {r["round"]: r for r in data["wmed"][4]}
        common = sorted(set(fa) & set(wm))
        pair_path = os.path.join(args.out, f"pairs_seed{seed}.csv")
        with open(pair_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "round",
                    "fedavg_test_loss",
                    "fedavg_test_acc",
                    "wmed_test_loss",
                    "wmed_test_acc",
                    "acc_diff_pp",
                    "loss_diff",
                    "fedavg_aggregate_s",
                    "wmed_aggregate_s",
                    "wmed_match_s",
                    "expert_nonid_pct",
                    "hidden_expert_nonid_pct",
                    "hidden_unit_moved_pct",
                    "hungarian_solves",
                ]
            )
            for t in common:
                a, b = fa[t], wm[t]
                w.writerow(
                    [
                        t,
                        f"{a['test_loss']:.6f}",
                        f"{a['test_acc']:.6f}",
                        f"{b['test_loss']:.6f}",
                        f"{b['test_acc']:.6f}",
                        f"{100.0 * (b['test_acc'] - a['test_acc']):.4f}",
                        f"{b['test_loss'] - a['test_loss']:.6f}",
                        f"{a['aggregate_time_s']:.4f}",
                        f"{b['aggregate_time_s']:.4f}",
                        "" if b["wm_match_time_s"] is None else f"{b['wm_match_time_s']:.4f}",
                        "" if b["wm_expert_nonid_frac"] is None else f"{b['wm_expert_nonid_frac']:.4f}",
                        ""
                        if b["wm_hidden_expert_nonid_frac"] is None
                        else f"{b['wm_hidden_expert_nonid_frac']:.4f}",
                        ""
                        if b["wm_hidden_unit_moved_frac"] is None
                        else f"{b['wm_hidden_unit_moved_frac']:.6f}",
                        "" if b["wm_hungarian_solves"] is None else str(b["wm_hungarian_solves"]),
                    ]
                )

        last = common[-1]
        final_a = fa[last]["test_acc"]
        final_b = wm[last]["test_acc"]
        # tail mean must be taken over the *same* rounds of both arms
        tail_rounds = common[-10:]
        tail_a = float(np.mean([fa[t]["test_acc"] for t in tail_rounds]))
        tail_b = float(np.mean([wm[t]["test_acc"] for t in tail_rounds]))
        diffs = [b["test_acc"] - a["test_acc"] for a, b in ((fa[t], wm[t]) for t in common)]
        nonzero_rounds = int(sum(1 for d in diffs if abs(d) > 1e-9))
        max_abs = float(np.max(np.abs(diffs))) if diffs else 0.0

        stats = [r for r in data["wmed"][4] if r["wm_match_time_s"] is not None]
        expert_nonid = max((r["wm_expert_nonid_frac"] or 0.0) for r in stats) if stats else None
        hidden_moved = max((r["wm_hidden_unit_moved_frac"] or 0.0) for r in stats) if stats else None
        mean_match_s = float(np.mean([r["wm_match_time_s"] for r in stats])) if stats else None
        mean_agg_a = float(np.mean([r["aggregate_time_s"] for r in data["fedavg"][4]]))
        mean_agg_b = float(np.mean([r["aggregate_time_s"] for r in data["wmed"][4]]))

        summary_rows.append(
            {
                "seed": seed,
                "fedavg_final_acc": final_a,
                "wmed_final_acc": final_b,
                "final_diff_pp": 100.0 * (final_b - final_a),
                "fedavg_tail10_acc": tail_a,
                "wmed_tail10_acc": tail_b,
                "tail10_diff_pp": 100.0 * (tail_b - tail_a),
                "rounds_compared": len(common),
                "rounds_with_nonzero_diff": nonzero_rounds,
                "max_abs_round_diff_pp": 100.0 * max_abs,
                "max_expert_nonid_pct": expert_nonid,
                "max_hidden_unit_moved_pct": hidden_moved,
                "mean_match_time_s": mean_match_s,
                "mean_fedavg_aggregate_s": mean_agg_a,
                "mean_wmed_aggregate_s": mean_agg_b,
            }
        )

        ax = axes[0][idx]
        for alg, label, color, style in ARMS:
            if alg not in data:
                continue
            _, _, _, _, rows = data[alg]
            ax.plot(
                [r["round"] for r in rows],
                [r["test_acc"] for r in rows],
                label=label,
                color=color,
                linestyle=style,
                linewidth=1.6,
            )
        ax.set_xlabel("Communication round", fontsize=10)
        ax.set_ylabel("Global test accuracy", fontsize=10)
        ax.set_title(f"seed {seed}", fontsize=11)
        ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)
        ax.legend(fontsize=8, frameon=False)
        ax.set_ylim(bottom=0)

        # second row: test loss (also identical), and the per-round difference
        ax2 = axes[1][idx]
        for alg, label, color, style in ARMS:
            if alg not in data:
                continue
            _, _, _, _, rows = data[alg]
            ax2.plot(
                [r["round"] for r in rows],
                [r["test_loss"] for r in rows],
                label=label,
                color=color,
                linestyle=style,
                linewidth=1.6,
            )
        ax2.set_xlabel("Communication round", fontsize=10)
        ax2.set_ylabel("Global test loss", fontsize=10)
        ax2.grid(alpha=0.3, linestyle="--", linewidth=0.5)
        ax2.legend(fontsize=8, frameon=False)

        ax3 = axes[2][idx]
        ax3.axhline(0.0, color="black", linewidth=1.0)
        ax3.plot(
            common,
            [100.0 * (wm[t]["test_acc"] - fa[t]["test_acc"]) for t in common],
            color=C_WM,
            linewidth=1.6,
        )
        ax3.set_xlabel("Communication round", fontsize=10)
        ax3.set_ylabel("Acc(WM+FedAvg) - Acc(FedAvg)  [pp]", fontsize=9)
        ax3.set_ylim(-0.5, 0.5)
        ax3.grid(alpha=0.3, linestyle="--", linewidth=0.5)
        ax3.text(
            0.03,
            0.92,
            f"max |diff| = {100.0 * max_abs:.2e} pp",
            transform=ax3.transAxes,
            fontsize=8,
            va="top",
        )

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"figure_wm_fl.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    if summary_rows:
        keys = list(summary_rows[0].keys())
        with open(os.path.join(args.out, "summary_pairs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in summary_rows:
                w.writerow({k: ("" if row[k] is None else row[k]) for k in keys})

        diffs = [row["final_diff_pp"] for row in summary_rows]
        tail_diffs = [row["tail10_diff_pp"] for row in summary_rows]
        agg = {
            "n_seeds": len(summary_rows),
            "final_diff_pp_mean": float(mean(diffs)),
            "final_diff_pp_std": float(pstdev(diffs)) if len(diffs) > 1 else 0.0,
            "tail10_diff_pp_mean": float(mean(tail_diffs)),
            "tail10_diff_pp_std": float(pstdev(tail_diffs)) if len(tail_diffs) > 1 else 0.0,
            "all_same_sign": bool(len(set(d > 0 for d in diffs)) == 1 and all(d != 0 for d in diffs)),
            "signs": [("+" if d > 0 else ("-" if d < 0 else "0")) for d in diffs],
        }
        with open(os.path.join(args.out, "summary_pairs.json"), "w") as f:
            json.dump({"final_vs_fedavg": agg, "per_seed": summary_rows}, f, indent=2)

        print("\n| Seed | FedAvg final | WM+FedAvg final | diff (pp) | tail-10 diff (pp) |", flush=True)
        for row in summary_rows:
            print(
                f"| {row['seed']} | {100 * row['fedavg_final_acc']:.3f} | "
                f"{100 * row['wmed_final_acc']:.3f} | {row['final_diff_pp']:+.4f} | "
                f"{row['tail10_diff_pp']:+.4f} |",
                flush=True,
            )
        print(
            f"| mean±std | | | {agg['final_diff_pp_mean']:+.4f} ± {agg['final_diff_pp_std']:.4f} | "
            f"{agg['tail10_diff_pp_mean']:+.4f} ± {agg['tail10_diff_pp_std']:.4f} |",
            flush=True,
        )
        print(f"\nsigns: {agg['signs']}  all_same_sign={agg['all_same_sign']}", flush=True)
        print(f"wrote {args.out}/summary_pairs.csv", flush=True)


if __name__ == "__main__":
    main()
