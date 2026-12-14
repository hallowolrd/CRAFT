"""Figures and a short report for the CRAFT diagnostics.

Usage::

    PYTHONPATH=. python tools/analyze_craft_diagnostics.py <run_dir>

Figures (written to ``<run_dir>/diagnostics/figures``):

1. eta / gamma over the rounds, per expert
2. routing stability: adjacent-round cosine and JS divergence, plus P(e|c)
3. Spearman correlation between activation count and the three stability scores
4. singular spectrum: sigma_min/sigma_max, condition number, rank drop,
   realised amplification
5. alignment error and residual conflict rate
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.craft_diagnostics import js_divergence, spearman  # noqa: E402

BLOCK_COLORS = {2: "#1f77b4", 4: "#d62728", 6: "#2ca02c"}


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def series(rows, field, blocks=None):
    points = defaultdict(list)
    for row in rows:
        if blocks is not None and int(row["block"]) not in blocks:
            continue
        points[int(row["round"])].append(num(row[field]))
    rounds = sorted(points)
    return rounds, [float(np.nanmean(points[r])) if points[r] else float("nan") for r in rounds]


def figure_history(group_rows, expert_rows, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, field in zip(axes[:2], ("eta", "gamma")):
        for block in (2, 4, 6):
            rows = [r for r in expert_rows if r["variant"] == "rollup_actual" and int(r["block"]) == block]
            for expert in range(4):
                key = [r for r in rows if int(r["expert"]) == expert]
                if not key:
                    continue
                xs = [int(r["round"]) for r in key]
                ys = [num(r[field]) for r in key]
                ax.plot(xs, ys, lw=1.1, color=BLOCK_COLORS[block], alpha=0.5 + 0.15 * expert)
            xs, ys = series(rows, field)
            if xs:
                ax.plot(xs, ys, lw=2.0, color=BLOCK_COLORS[block], label=f"Block {block} (mean)")
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xlabel("Communication round")
        ax.set_ylabel(field)
        ax.set_title(f"{field} of the historical direction")
        ax.grid(alpha=0.3, ls="--")
        ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    for block in (2, 4, 6):
        rows = [r for r in expert_rows if r["variant"] == "rollup_actual" and int(r["block"]) == block]
        xs, ys = series(rows, "update_norm")
        hx, hy = series(rows, "history_norm")
        if xs:
            ax.plot(xs, ys, lw=1.8, color=BLOCK_COLORS[block], label=f"Block {block} |g|")
            ax.plot(hx, hy, lw=1.0, ls="--", color=BLOCK_COLORS[block], alpha=0.7, label=f"Block {block} |h|")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("norm")
    ax.set_title("Update norm vs history norm")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_history_share.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_routing(route_rows, out_dir):
    per = defaultdict(dict)  # (layer, expert) -> round -> vector
    for row in route_rows:
        layer, expert, rnd = int(row["layer"]), int(row["expert"]), int(row["round"])
        per[(layer, expert)].setdefault(rnd, [0.0] * 10)
        cls = int(row["class"])
        value = num(row["p_class_given_expert"])
        if cls < 10 and not np.isnan(value):
            per[(layer, expert)][rnd][cls] = value

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, metric in zip(axes, ("cosine", "js")):
        for (layer, expert), by_round in sorted(per.items()):
            rounds = sorted(by_round)
            xs, ys = [], []
            for prev, cur in zip(rounds, rounds[1:]):
                a, b = by_round[prev], by_round[cur]
                value = (
                    float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                    if metric == "cosine"
                    else js_divergence(a, b)
                )
                xs.append(cur)
                ys.append(value)
            ax.plot(xs, ys, lw=1.0, alpha=0.7, label=f"L{layer}E{expert}")
        ax.set_xlabel("Communication round")
        ax.set_ylabel("adjacent-round cosine" if metric == "cosine" else "adjacent-round JS")
        ax.set_title("Class-routing stability" + (" (1 = identical)" if metric == "cosine" else ""))
        ax.grid(alpha=0.3, ls="--")
    axes[1].legend(fontsize=6, ncol=2, frameon=False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig2_routing_stability.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_correlation(client_rows, out_dir):
    by_round = defaultdict(list)
    for row in client_rows:
        by_round[int(row["round"])].append(row)
    rounds = sorted(by_round)
    fields = [
        ("cos_to_own_previous", "s^a: own previous round", "#1f77b4"),
        ("cos_to_aggregate", "s^b: aggregate direction", "#d62728"),
        ("cos_to_leave_one_out", "s^c: leave-one-out mean", "#2ca02c"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for field, label, color in fields:
        xs, ys = [], []
        for rnd in rounds:
            rows = by_round[rnd]
            values = [num(r[field]) for r in rows]
            weights = [num(r["activation_count"]) for r in rows]
            corr = spearman(weights, values)
            if corr is not None:
                xs.append(rnd)
                ys.append(corr)
        axes[0].plot(xs, ys, lw=1.6, color=color, label=label)
        if xs:
            axes[0].axhline(float(np.nanmean(ys)), color=color, lw=0.8, ls=":")
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_ylim(-1, 1)
    axes[0].set_xlabel("Communication round")
    axes[0].set_ylabel("Spearman corr(activation, stability)")
    axes[0].set_title("Does a high activation count mean a more reliable client?")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(alpha=0.3, ls="--")

    for field, label, color in fields:
        xs, ys = [], []
        for rnd in rounds:
            values = [num(r[field]) for r in by_round[rnd]]
            xs.append(rnd)
            ys.append(float(np.nanmean(values)) if values else float("nan"))
        axes[1].plot(xs, ys, lw=1.6, color=color, label=label)
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_ylim(-1, 1)
    axes[1].set_xlabel("Communication round")
    axes[1].set_ylabel("mean cosine")
    axes[1].set_title("Average direction stability")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=0.3, ls="--")
    fig.tight_layout()
    path = os.path.join(out_dir, "fig3_activation_vs_stability.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_spectrum(group_rows, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fields = [
        ("sigma_ratio", "sigma_min / sigma_max", axes[0][0]),
        ("rank_drop_ratio", "share of directions dropped by pinv", axes[0][1]),
        ("amplification", "realised amplification |correction|/|residual|", axes[1][0]),
        ("rank_pinv", "effective rank kept by pinv (out of 10)", axes[1][1]),
    ]
    for field, title, ax in fields:
        for block in (2, 4, 6):
            rows = [r for r in group_rows if int(r["block"]) == block]
            xs, ys = series(rows, field)
            if xs:
                ax.plot(xs, ys, lw=1.5, color=BLOCK_COLORS[block], label=f"Block {block}")
        ax.set_xlabel("Communication round")
        ax.set_title(title)
        ax.grid(alpha=0.3, ls="--")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig4_singular_spectrum.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_alignment(group_rows, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for block in (2, 4, 6):
        rows = [r for r in group_rows if int(r["block"]) == block]
        xs, ys = series(rows, "alignment_error")
        if xs:
            axes[0].plot(xs, ys, lw=1.6, color=BLOCK_COLORS[block], label=f"Block {block}")
        xs, ys = series(rows, "conflict_rate")
        if xs:
            axes[1].plot(xs, ys, lw=1.6, color=BLOCK_COLORS[block], label=f"Block {block}")
    axes[0].set_title("Alignment error |U g - rho| / |rho|")
    axes[0].set_xlabel("Communication round")
    axes[0].grid(alpha=0.3, ls="--")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].axhline(0.5, color="grey", lw=0.8, ls=":")
    axes[1].set_title("Residual conflict rate after aggregation")
    axes[1].set_xlabel("Communication round")
    axes[1].set_ylabel("fraction of clients with u_i . g < 0")
    axes[1].grid(alpha=0.3, ls="--")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig5_alignment_conflict.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(summary, group_rows, expert_rows, client_rows, out_dir, figures):
    def mean(rows, field):
        values = [num(r[field]) for r in rows if np.isfinite(num(r[field]))]
        return float(np.mean(values)) if values else float("nan")

    lines = [
        "# CRAFT 诊断报告（自动生成）",
        "",
        f"- 算法：{summary.get('config', {}).get('alg')} | 客户端 {summary.get('config', {}).get('clients')} "
        f"| 每轮 {summary.get('config', {}).get('frac')} | 轮数 {summary.get('config', {}).get('rounds')}",
        f"- 诊断轮数：{summary.get('diagnosed_rounds')}；总耗时 "
        f"{summary.get('total_diagnostic_seconds')} s",
        "",
        "## 1. 分阶段汇总",
        "",
        "| 阶段 | eta | gamma | σ_min/σ_max | pinv 秩 | 丢弃比例 | 对齐误差 | 剩余冲突率 | 放大系数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in summary.get("stages", {}).items():
        lines.append(
            f"| {name} | {_f(stats.get('group_eta'))} | {_f(stats.get('group_gamma'))} | "
            f"{_f(stats.get('group_sigma_ratio'))} | {_f(stats.get('group_rank_pinv'))} | "
            f"{_f(stats.get('group_rank_drop_ratio'))} | {_f(stats.get('group_alignment_error'))} | "
            f"{_f(stats.get('group_conflict_rate'))} | {_f(stats.get('group_amplification'))} |"
        )
    lines += [
        "",
        "## 2. 激活次数与方向稳定性（Spearman）",
        "",
        "| 阶段 | s^a 自身跨轮 | s^b 与聚合方向 | s^c 留一法 |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in summary.get("stages", {}).items():
        lines.append(
            f"| {name} | {_f(stats.get('spearman_activation_vs_cos_previous'))} | "
            f"{_f(stats.get('spearman_activation_vs_cos_aggregate'))} | "
            f"{_f(stats.get('spearman_activation_vs_cos_loo'))} |"
        )
    lines += ["", "## 3. 类别路由稳定性（相邻轮均值 / 首末轮）", "",
              "| 层-专家 | 相邻余弦 | 相邻JS | 首末余弦 | 首末JS |", "|---|---:|---:|---:|---:|"]
    for key, info in sorted(summary.get("routing_similarity", {}).items()):
        lines.append(
            f"| {key} | {_f(info.get('adjacent_cosine_mean'))} | {_f(info.get('adjacent_js_mean'))} | "
            f"{_f(info.get('first_last_cosine'))} | {_f(info.get('first_last_js'))} |"
        )
    lines += ["", "## 4. 逐专家（末 50 轮均值）", "",
              "| 专家 | eta | gamma | |g| | 放大系数 |", "|---|---:|---:|---:|---:|"]
    last_rounds = sorted({int(r["round"]) for r in expert_rows})[-50:]
    for block in (2, 4, 6):
        for expert in range(4):
            rows = [r for r in expert_rows if r["variant"] == "rollup_actual"
                    and int(r["block"]) == block and int(r["expert"]) == expert
                    and int(r["round"]) in last_rounds]
            if not rows:
                continue
            lines.append(
                f"| B{block}E{expert} | {_f(mean(rows, 'eta'))} | {_f(mean(rows, 'gamma'))} | "
                f"{_f(mean(rows, 'update_norm'))} | {_f(mean(rows, 'amplification'))} |"
            )
    lines += ["", "## 5. 图表", ""]
    for figure in figures:
        lines.append(f"- `{os.path.basename(figure)}`")
    lines += ["", "## 6. 自动判读", ""]
    all_stats = summary.get("stages", {}).get("all_1_500", {})
    lines.append(
        f"- 历史方向贡献：eta={_f(all_stats.get('group_eta'))}，gamma={_f(all_stats.get('group_gamma'))}。"
        "eta 高说明每轮的专家更新大部分是上一轮方向的延续；gamma 高说明历史方向几乎全部落在客户端张成空间之外。"
    )
    lines.append(
        f"- 伪逆截断：平均保留秩 {_f(all_stats.get('group_rank_pinv'))}/10，丢弃比例 "
        f"{_f(all_stats.get('group_rank_drop_ratio'))}；对齐误差 {_f(all_stats.get('group_alignment_error'))}。"
    )
    lines.append(
        f"- 剩余冲突率 {_f(all_stats.get('group_conflict_rate'))}（0.5 代表与随机方向相同）。"
    )
    path = os.path.join(out_dir, "craft_diagnostic_report.md")
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def _f(value, ndigits=4):
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{ndigits}f}"


def main(argv):
    if len(argv) < 2:
        raise SystemExit("usage: analyze_craft_diagnostics.py <run_dir>")
    run_dir = argv[1]
    diag_dir = os.path.join(run_dir, "diagnostics") if os.path.isdir(os.path.join(run_dir, "diagnostics")) else run_dir
    out_dir = os.path.join(diag_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)

    group_rows = load(os.path.join(diag_dir, "craft_group_diagnostics.csv"))
    expert_rows = load(os.path.join(diag_dir, "craft_expert_diagnostics.csv"))
    client_rows = load(os.path.join(diag_dir, "craft_client_diagnostics.csv"))
    route_rows = load(os.path.join(diag_dir, "craft_route_class.csv"))
    summary_path = os.path.join(diag_dir, "craft_diag_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    if not group_rows:
        raise SystemExit(f"no diagnostics under {diag_dir}")

    figures = [
        figure_history(group_rows, expert_rows, out_dir),
        figure_routing(route_rows, out_dir),
        figure_correlation(client_rows, out_dir),
        figure_spectrum(group_rows, out_dir),
        figure_alignment(group_rows, out_dir),
    ]
    report = write_report(summary, group_rows, expert_rows, client_rows, out_dir, figures)
    print(f"rounds: {summary.get('diagnosed_rounds')} | groups/round: {len(group_rows) // max(len(summary.get('stages', {})), 1)}")
    for figure in figures:
        print(f"figure -> {figure}")
    print(f"report -> {report}")
    all_stats = summary.get("stages", {}).get("all_1_500", {})
    print(
        f"eta {_f(all_stats.get('group_eta'))} | gamma {_f(all_stats.get('group_gamma'))} | "
        f"pinv rank {_f(all_stats.get('group_rank_pinv'))} | drop {_f(all_stats.get('group_rank_drop_ratio'))} | "
        f"align {_f(all_stats.get('group_alignment_error'))} | conflict {_f(all_stats.get('group_conflict_rate'))}"
    )


if __name__ == "__main__":
    main(sys.argv)
