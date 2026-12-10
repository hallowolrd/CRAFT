"""Plots and a short report for the FedAvg update diagnostics.

Usage::

    PYTHONPATH=. python tools/analyze_fedavg_diagnostics.py <run_dir>
    PYTHONPATH=. python tools/analyze_fedavg_diagnostics.py <run_dir>/diagnostics

``<run_dir>`` is the directory that contains ``diagnostics/`` (the per-run
folder created by ``create_folder``).  All figures go to
``diagnostics/figures/`` next to a Markdown report.

Figures
-------
1. update retention ratio per parameter group vs round
2. expert update-conflict heatmaps (retention and pairwise cosine)
3. expert activation distribution (tokens, coverage, effective clients)
4. update energy share of shared / router / expert groups vs round
5. client token count vs local update norm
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

BLOCKS = (2, 4, 6)
BLOCK_COLORS = {2: "#1f77b4", 4: "#d62728", 6: "#2ca02c"}
TYPE_COLORS = {"shared": "#4c72b0", "router": "#dd8452", "expert": "#55a868"}


def _num(value):
    """Parse a CSV cell into a float, returning NaN for empty/invalid cells."""
    if value is None:
        return float("nan")
    text = str(value).strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def load_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_diag_dir(argv):
    if len(argv) < 2:
        raise SystemExit("usage: analyze_fedavg_diagnostics.py <run_dir_with_diagnostics>")
    root = argv[1]
    if os.path.isdir(os.path.join(root, "diagnostics")):
        return os.path.join(root, "diagnostics")
    if os.path.basename(os.path.normpath(root)) == "diagnostics":
        return root
    raise SystemExit(f"No diagnostics/ directory under {root}")


def parse_groups(rows):
    """Return ordered group names per type."""
    order = {"shared": [], "router": [], "expert": []}
    for row in rows:
        name = row["group_name"]
        kind = row["group_type"]
        if name not in order[kind]:
            order[kind].append(name)
    return order


def series(rows, group_name, field):
    points = [(int(r["round"]), _num(r[field])) for r in rows if r["group_name"] == group_name]
    points.sort()
    return [p[0] for p in points], [p[1] for p in points]


# --------------------------------------------------------------------- figure 1
def orthogonal_baseline(rows):
    """Retention a purely orthogonal client set would reach: 1 / sqrt(N).

    ``N`` is the typical number of participating clients; the sample weights are
    close to uniform at that size, so ``sum p_i^2 ~ 1/N``.
    """
    counts = [_num(r["selected_clients"]) for r in rows]
    counts = [c for c in counts if np.isfinite(c) and c > 0]
    if not counts:
        return float("nan")
    return float(1.0 / np.sqrt(np.median(counts)))


def figure_retention(rows, groups, rounds, out_dir):
    index = {rnd: i for i, rnd in enumerate(rounds)}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    panels = [
        ("shared", groups["shared"], "Shared backbone"),
        ("router", groups["router"], "Router groups"),
        ("expert", groups["expert"], "Expert groups"),
    ]
    for ax, (kind, names, title) in zip(axes, panels):
        for name in names:
            xs, ys = series(rows, name, "retention_ratio")
            if kind == "expert":
                block = int(name.split("_")[1].replace("Block", ""))
                expert = int(name.rsplit("_E", 1)[1])
                ax.plot([index[x] for x in xs], ys, marker="o", ms=3.5, lw=1.2,
                        color=BLOCK_COLORS[block], alpha=0.45 + 0.15 * expert, label=name)
            else:
                ax.plot([index[x] for x in xs], ys, marker="o", ms=4, lw=1.6, label=name)
        ax.set_title(title)
        ax.set_xlabel("Communication round")
        ax.set_xticks(range(len(rounds)))
        ax.set_xticklabels([str(r) for r in rounds], fontsize=8)
        ax.grid(alpha=0.3, ls="--")
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.axhline(orthogonal_baseline(rows), color="grey", lw=0.9, ls="--")
        ax.set_ylim(0, 1.05)
        if len(names) <= 4:
            ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("Update retention ratio")
    if len(groups["expert"]) > 4:
        handles = [
            plt.Line2D([], [], color=BLOCK_COLORS[b], lw=1.6, label=f"Block {b}")
            for b in BLOCKS
        ]
        axes[2].legend(handles=handles, fontsize=8, frameon=False)
    baseline = orthogonal_baseline(rows)
    fig.suptitle(
        "FedAvg update retention per parameter group "
        f"(dotted = perfect coherence, dashed = orthogonal baseline 1/sqrt(N) = {baseline:.2f})",
        y=1.02,
    )
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_update_retention.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------- figure 2
def _heatmap(ax, matrix, rows_labels, rounds, title, cmap, vmin=None, vmax=None):
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(rounds)))
    ax.set_xticklabels([str(r) for r in rounds], fontsize=8, rotation=45)
    ax.set_yticks(range(len(rows_labels)))
    ax.set_yticklabels(rows_labels, fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Communication round")
    return im


def figure_conflict_heatmap(rows, groups, rounds, out_dir):
    names = groups["expert"]
    metrics = [
        ("retention_ratio", "Update retention ratio", "viridis", 0.0, 1.0),
        ("pairwise_cosine_mean", "Weighted pairwise cosine mean", "coolwarm", -0.5, 1.0),
        ("opposition_rate", "Opposition rate", "magma", 0.0, 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (field, title, cmap, lo, hi) in zip(axes, metrics):
        matrix = np.full((len(names), len(rounds)), np.nan)
        for i, name in enumerate(names):
            for j, rnd in enumerate(rounds):
                for row in rows:
                    if row["group_name"] == name and int(row["round"]) == rnd:
                        matrix[i, j] = _num(row[field])
        image = _heatmap(ax, matrix, names, rounds, title, cmap, lo, hi)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Expert update conflict by MoE block and round", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig2_expert_conflict_heatmap.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------- figure 3
def figure_activation(rows, groups, rounds, out_dir, client_rows=None):
    names = groups["expert"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.4))

    xs = np.arange(len(names))
    tokens = defaultdict(list)
    for name in names:
        for row in rows:
            if row["group_name"] == name:
                tokens[name].append(_num(row["total_tokens"]))
    ax = axes[0][0]
    ax.bar(xs, [np.nanmean(tokens[n]) if tokens[n] else np.nan for n in names],
           color=[BLOCK_COLORS[int(n.split("_")[1].replace("Block", ""))] for n in names])
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace("Expert_Block", "B").replace("_E", "E") for n in names],
                       rotation=45, fontsize=8)
    ax.set_ylabel("Mean pooled tokens per round")
    ax.set_title("(a) Expert token volume (mean over diagnosed rounds)")
    ax.grid(axis="y", alpha=0.3, ls="--")

    ax = axes[0][1]
    coverage = []
    for name in names:
        vals = [(_num(row["clients_using"]) / max(_num(row["selected_clients"]), 1), _num(row["selected_clients"]))
                for row in rows if row["group_name"] == name]
        coverage.append(np.nanmean([v[0] for v in vals]) if vals else np.nan)
    ax.bar(xs, coverage, color=[BLOCK_COLORS[int(n.split("_")[1].replace("Block", ""))] for n in names])
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace("Expert_Block", "B").replace("_E", "E") for n in names],
                       rotation=45, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of participating clients")
    ax.set_title("(b) Client coverage per expert")
    ax.grid(axis="y", alpha=0.3, ls="--")

    ax = axes[1][0]
    eff = []
    for name in names:
        vals = [_num(row["effective_active_clients"]) for row in rows if row["group_name"] == name]
        eff.append(np.nanmean(vals) if vals else np.nan)
    ax.bar(xs, eff, color=[BLOCK_COLORS[int(n.split("_")[1].replace("Block", ""))] for n in names])
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace("Expert_Block", "B").replace("_E", "E") for n in names],
                       rotation=45, fontsize=8)
    ax.set_ylabel("N_eff = 1 / sum q_i^2")
    ax.set_title("(c) Effective active clients per expert")
    ax.grid(axis="y", alpha=0.3, ls="--")

    ax = axes[1][1]
    for block in BLOCKS:
        block_names = [n for n in names if n.startswith(f"Expert_Block{block}_")]
        for name in block_names:
            xs_r, ys_r = series(rows, name, "update_energy_share")
            index = {rnd: i for i, rnd in enumerate(sorted({int(r["round"]) for r in rows}))}
            ax.plot([index[x] for x in xs_r], ys_r, marker="o", ms=3, lw=1.1,
                    color=BLOCK_COLORS[block],
                    alpha=0.5 + 0.15 * int(name.rsplit("_E", 1)[1]))
        ax.plot([], [], color=BLOCK_COLORS[block], lw=1.4, label=f"Block {block}")
    rounds_all = sorted({int(r["round"]) for r in rows})
    ax.set_xticks(range(len(rounds_all)))
    ax.set_xticklabels([str(r) for r in rounds_all], fontsize=8)
    ax.set_ylabel("Update energy share")
    ax.set_xlabel("Communication round")
    ax.set_title("(d) Expert share of the global update energy")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, ls="--")

    fig.suptitle("Expert activation distribution", y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig3_expert_activation.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------- figure 4
def figure_energy(rows, rounds, out_dir):
    totals = {}
    for rnd in rounds:
        block_rows = [r for r in rows if int(r["round"]) == rnd]
        for kind in ("shared", "router", "expert"):
            values = [_num(r["update_energy_share"]) for r in block_rows if r["group_type"] == kind]
            totals[(rnd, kind)] = float(np.nansum(values)) if values else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    stacked = [np.array([totals[(r, k)] for r in rounds]) for k in ("shared", "router", "expert")]
    ax.stackplot(range(len(rounds)), stacked[0], stacked[1], stacked[2],
                 labels=["Shared backbone", "Router", "Expert"],
                 colors=[TYPE_COLORS["shared"], TYPE_COLORS["router"], TYPE_COLORS["expert"]],
                 alpha=0.85)
    ax.set_xticks(range(len(rounds)))
    ax.set_xticklabels([str(r) for r in rounds], fontsize=8, rotation=45)
    ax.set_ylabel("Share of total update energy")
    ax.set_xlabel("Communication round")
    ax.set_title("(a) Energy share by parameter type")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_ylim(0, 1.0)

    ax = axes[1]
    for kind in ("shared", "router", "expert"):
        ax.plot(range(len(rounds)), [totals[(r, kind)] for r in rounds], marker="o",
                lw=1.8, color=TYPE_COLORS[kind], label=kind)
    ax.set_yscale("log")
    ax.set_xticks(range(len(rounds)))
    ax.set_xticklabels([str(r) for r in rounds], fontsize=8, rotation=45)
    ax.set_ylabel("Energy share (log)")
    ax.set_xlabel("Communication round")
    ax.set_title("(b) Same shares on a log axis")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, ls="--")

    fig.suptitle("Where the global FedAvg update energy actually sits", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig4_update_energy_share.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------- figure 5
def figure_activation_vs_norm(client_rows, groups, summary, out_dir):
    names = groups["expert"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    for name in names:
        block = int(name.split("_")[1].replace("Block", ""))
        pts = [
            (_num(r["token_count"]), _num(r["local_update_norm"]))
            for r in client_rows
            if r["group_name"] == name and _num(r["token_count"]) > 0
        ]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=9, alpha=0.35, color=BLOCK_COLORS[block],
                   label=f"Block {block}" if name.endswith("_E0") else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tokens dispatched to the expert by the client (log)")
    ax.set_ylabel("Client local update norm for that expert (log)")
    ax.set_title("(a) Token count vs update magnitude")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3, ls="--", which="both")

    ax = axes[1]
    labels = []
    values = []
    for name in names:
        corr = (summary.get("by_group", {}).get(name, {}) or {}).get("corr_tokens_vs_update_norm")
        labels.append(name.replace("Expert_Block", "B").replace("_E", "E"))
        values.append(float("nan") if corr is None else float(corr))
    xs = np.arange(len(labels))
    ax.bar(xs, values, color=[BLOCK_COLORS[int(n.split("_")[1].replace("Block", ""))] for n in names])
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("Pearson r (tokens, update norm)")
    ax.set_title("(b) Per-expert correlation over clients and rounds")
    ax.grid(axis="y", alpha=0.3, ls="--")

    fig.suptitle("Does activation frequency drive the parameter update?", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig5_activation_vs_update.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------- report
def write_report(rows, groups, rounds, summary, out_dir, figures):
    by_group = summary.get("by_group", {})
    by_type = summary.get("by_type", {})

    def table(names):
        head = "| group | retention | pairwise cos | opposition | energy share |\n|---|---:|---:|---:|---:|\n"
        body = ""
        for name in names:
            info = by_group.get(name, {})
            body += (
                f"| {name} | {_f(info.get('mean_retention_ratio'))} | "
                f"{_f(info.get('mean_pairwise_cosine'))} | {_f(info.get('mean_opposition_rate'))} | "
                f"{_f(info.get('mean_energy_share'))} |\n"
            )
        return head + body

    def per_round(kind, field):
        lines = ["| round | " + " | ".join(groups[kind]) + " |"]
        lines.append("|---|" + "---:|" * len(groups[kind]))
        for rnd in rounds:
            cells = []
            for name in groups[kind]:
                value = float("nan")
                for row in rows:
                    if row["group_name"] == name and int(row["round"]) == rnd:
                        value = _num(row[field])
                cells.append(_f(value))
            lines.append(f"| {rnd} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    expert_tokens = [
        (name, by_group.get(name, {}).get("mean_total_tokens"),
         by_group.get(name, {}).get("mean_clients_using"),
         by_group.get(name, {}).get("mean_effective_active_clients"),
         by_group.get(name, {}).get("mean_activation_tv_distance"),
         by_group.get(name, {}).get("corr_tokens_vs_update_norm"))
        for name in groups["expert"]
    ]

    lines = [
        "# FedAvg 诊断报告（自动生成）",
        "",
        f"- 诊断轮次：{summary.get('diagnosed_rounds')}",
        f"- 参数组数：{summary.get('num_param_groups')}",
        f"- 每次诊断平均耗时：{_f(float(summary.get('total_diagnostic_seconds', 0.0)) / max(len(summary.get('diagnosed_rounds') or [1]), 1), 1)} s",
        "",
        "## 1. 参数组平均指标",
        "",
        "### Shared backbone",
        table(groups["shared"]),
        "### Router",
        table(groups["router"]),
        "### Expert",
        table(groups["expert"]),
        "## 2. 类型汇总",
        "",
        "| type | groups | retention | pairwise cos | opposition | energy share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind in ("shared", "router", "expert"):
        info = by_type.get(kind, {})
        lines.append(
            f"| {kind} | {info.get('num_groups')} | {_f(info.get('mean_retention_ratio'))} | "
            f"{_f(info.get('mean_pairwise_cosine'))} | {_f(info.get('mean_opposition_rate'))} | "
            f"{_f(info.get('mean_energy_share'))} |"
        )

    lines += [
        "",
        "## 3. 每轮 Shared 保留率",
        "",
        per_round("shared", "retention_ratio"),
        "",
        "## 4. 每轮 Expert 保留率",
        "",
        per_round("expert", "retention_ratio"),
        "",
        "## 5. 每轮 Expert 更新能量占比",
        "",
        per_round("expert", "update_energy_share"),
        "",
        "## 6. 专家激活",
        "",
        "| expert | mean tokens | mean clients using | N_eff | TV vs sample weight | corr(tokens, ||Δ||) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, tokens, using, neff, tv, corr in expert_tokens:
        lines.append(
            f"| {name} | {_f(tokens, 0)} | {_f(using, 1)} | {_f(neff, 2)} | {_f(tv, 4)} | {_f(corr, 3)} |"
        )

    lines += ["", "## 7. 图表", ""]
    for figure in figures:
        lines.append(f"- `{os.path.basename(figure)}`")

    lines += ["", "## 8. 结论要点（自动判读）", ""]
    lines += _auto_conclusions(summary, groups, rows)

    path = os.path.join(out_dir, "diagnostic_report.md")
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


def _auto_conclusions(summary, groups, rows):
    by = summary.get("by_type", {})
    out = []
    shared_r = by.get("shared", {}).get("mean_retention_ratio")
    expert_r = by.get("expert", {}).get("mean_retention_ratio")
    router_r = by.get("router", {}).get("mean_retention_ratio")
    baseline = orthogonal_baseline(rows)
    out.append(
        f"- 保留率：Shared {_f(shared_r)}，Router {_f(router_r)}，Expert {_f(expert_r)}；"
        f"完全正交的客户端集合对应的理论值约为 {_f(baseline)}（1/sqrt(参与客户端数)）。"
        "保留率显著高于该值才说明存在真正的方向一致性，接近该值说明聚合只是几何稀释。"
    )
    out.append(
        f"- 方向一致性：Shared pairwise cos {_f(by.get('shared', {}).get('mean_pairwise_cosine'))}，"
        f"Expert {_f(by.get('expert', {}).get('mean_pairwise_cosine'))}。"
        "接近 0 表示彼此近似正交（互不冲突也互不加强），明显为负表示系统性对立。"
    )
    out.append(
        f"- 更新能量占比：Shared {_f(by.get('shared', {}).get('mean_energy_share'))}，"
        f"Router {_f(by.get('router', {}).get('mean_energy_share'))}，"
        f"Expert {_f(by.get('expert', {}).get('mean_energy_share'))}。"
        "这是参数更新幅度上的占比，不等于分类贡献，需要第二阶段消融确认。"
    )
    out.append(
        f"- 专家间差异：12 个专家保留率区间 "
        f"{_min_max(summary, 'mean_retention_ratio') or 'n/a'}，"
        f"能量占比区间 {_min_max(summary, 'mean_energy_share') or 'n/a'}。"
        "若三层差别明显，说明不同 MoE 层的问题不同，不能只看整体平均。"
    )
    return out


def _min_max(summary, field):
    values = []
    for name, info in summary.get("by_group", {}).items():
        if not name.startswith("Expert"):
            continue
        value = info.get(field)
        if value is not None and np.isfinite(float(value)):
            values.append(float(value))
    if not values:
        return None
    return f"{min(values):.4f} ~ {max(values):.4f}"


def main(argv):
    diag_dir = resolve_diag_dir(argv)
    global_csv = os.path.join(diag_dir, "fedavg_update_diagnostics.csv")
    client_csv = os.path.join(diag_dir, "fedavg_client_update_diagnostics.csv")
    summary_path = os.path.join(diag_dir, "fedavg_diagnostic_summary.json")
    if not os.path.exists(global_csv):
        raise SystemExit(f"missing {global_csv}")

    rows = load_rows(global_csv)
    client_rows = load_rows(client_csv) if os.path.exists(client_csv) else []
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    rounds = sorted({int(r["round"]) for r in rows})
    groups = parse_groups(rows)
    out_dir = os.path.join(diag_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)

    figures = [
        figure_retention(rows, groups, rounds, out_dir),
        figure_conflict_heatmap(rows, groups, rounds, out_dir),
        figure_activation(rows, groups, rounds, out_dir, client_rows),
        figure_energy(rows, rounds, out_dir),
        figure_activation_vs_norm(client_rows, groups, summary, out_dir),
    ]
    report = write_report(rows, groups, rounds, summary, out_dir, figures)

    print(f"rounds: {rounds}")
    print(f"groups: {len(groups['shared'])} shared, {len(groups['router'])} router, "
          f"{len(groups['expert'])} expert")
    for figure in figures:
        print(f"figure -> {figure}")
    print(f"report -> {report}")
    for line in _auto_conclusions(summary, groups, rows):
        print(line)


if __name__ == "__main__":
    main(sys.argv)
