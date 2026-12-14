"""Print the stage table of one CRAFT diagnostics run (compact console view)."""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def main(argv):
    diag = argv[1]
    summary = json.load(open(os.path.join(diag, "craft_diag_summary.json")))
    print("stage          eta    gamma  rank   drop  smin/smax   align  conflict   amp")
    for name, stats in summary["stages"].items():
        def fmt(key, digits=4):
            value = stats.get(key)
            return "  n/a" if value is None else f"{value:.{digits}f}"

        print(
            f"{name:<14s} {fmt('group_eta')} {fmt('group_gamma')} {fmt('group_rank_pinv', 2)} "
            f"{fmt('group_rank_drop_ratio')}   {fmt('group_sigma_ratio')}   "
            f"{fmt('group_alignment_error')}   {fmt('group_conflict_rate')}   {fmt('group_amplification')}"
        )
    print()
    print("spearman(activation, s^a / s^b / s^c):")
    for name, stats in summary["stages"].items():
        row = [
            None if stats.get(key) is None else round(stats[key], 3)
            for key in (
                "spearman_activation_vs_cos_previous",
                "spearman_activation_vs_cos_aggregate",
                "spearman_activation_vs_cos_loo",
            )
        ]
        print(f"  {name:<14s} {row}")

    experts = [
        row
        for row in csv.DictReader(open(os.path.join(diag, "craft_expert_diagnostics.csv")))
        if row["variant"] == "rollup_actual"
    ]
    last = [row for row in experts if int(row["round"]) >= 451]
    print()
    for block in (2, 4, 6):
        sub = [row for row in last if int(row["block"]) == block]
        if not sub:
            continue
        print(
            f"block{block} last50: eta={np.nanmean([num(r['eta']) for r in sub]):.4f} "
            f"gamma={np.nanmean([num(r['gamma']) for r in sub]):.4f} "
            f"|g|={np.nanmean([num(r['update_norm']) for r in sub]):.4f}"
        )

    routing = summary.get("routing_similarity", {})
    if routing:
        cosines = [v["adjacent_cosine_mean"] for v in routing.values() if v["adjacent_cosine_mean"] is not None]
        js = [v["adjacent_js_mean"] for v in routing.values() if v["adjacent_js_mean"] is not None]
        first_last = [v["first_last_cosine"] for v in routing.values() if v.get("first_last_cosine") is not None]
        print()
        print(
            f"routing: adjacent cosine {np.mean(cosines):.4f} | adjacent JS {np.mean(js):.4f} | "
            f"first-vs-last cosine {np.mean(first_last):.4f}"
        )


if __name__ == "__main__":
    main(sys.argv)
