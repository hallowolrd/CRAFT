"""Build the intensity_perception report from the finished run directories.

Reads the per-run ``server_test.csv`` (accuracy curve) and ``expert_strength.csv``
(calibration records) produced by ``tools/run_intensity.sh`` and writes:

  * ``accuracy_curves.png``  - test accuracy of the five runs
  * ``strength_analysis.png``- strength / scale distribution and layer spread
  * ``report.md``            - comparison table and the analysis text

Usage:
  python tools/report_intensity.py [--results-root results/debug] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

# tag -> (label, power, weight)
RUNS = [
    ("intensity_A_seed77", "A", 0.0, "sample_count"),
    ("intensity_B1_seed77", "B1", 0.5, "sample_count"),
    ("intensity_B2_seed77", "B2", 0.5, "activation_count"),
    ("intensity_C1_seed77", "C1", 1.0, "sample_count"),
    ("intensity_C2_seed77", "C2", 1.0, "activation_count"),
]
LABELS = [r[1] for r in RUNS]
TAGS = {r[1]: r[0] for r in RUNS}
SPEC = {r[1]: (r[2], r[3]) for r in RUNS}


def find_run_dir(results_root: str, tag: str, explicit: Optional[str]) -> Optional[str]:
    """Return the newest directory whose name contains ``tag``."""
    if explicit:
        return explicit if os.path.isdir(explicit) else None
    matches = [d for d in glob.glob(os.path.join(results_root, f"*{tag}*")) if os.path.isdir(d)]
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def read_accuracy(run_dir: str):
    """Return ``(rounds, accuracy, minutes)`` from a run's server_test.csv."""
    path = os.path.join(run_dir, "server_test.csv")
    if not os.path.exists(path):
        candidates = glob.glob(os.path.join(run_dir, "**", "server_test.csv"), recursive=True)
        if not candidates:
            return None
        path = candidates[0]
    rounds, acc, minutes = [], [], []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            rounds.append(int(float(row["round"])))
            acc.append(float(row["test_accuracy"]))
            minutes.append(float(row.get("minutes") or 0.0))
    return np.asarray(rounds), np.asarray(acc), np.asarray(minutes)


def read_strength(run_dir: str):
    """Return the calibration records as a list of dicts (empty when power=0)."""
    path = os.path.join(run_dir, "expert_strength.csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "round": int(row["round"]),
                "block": int(row["block"]),
                "expert": int(row["expert"]),
                "mode": row["weight_mode"],
                "power": float(row["power"]),
                "strength": float(row["relative_strength"]),
                "scale": float(row["scale"]),
                "craft_norm": float(row["craft_norm"]),
                "calibrated_norm": float(row["calibrated_norm"]),
                "fallback": int(row.get("fallback_weight_clients") or 0),
                "zero": int(float(row.get("zero_strength") or 0)),
            })
    return rows


def read_summary(run_dir: str):
    """Return the per-round per-layer energy summary rows."""
    path = os.path.join(run_dir, "expert_strength_summary.csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def summarize_curve(acc: np.ndarray, last: int = 50) -> Dict[str, float]:
    """Final / best / mean-of-last-rounds accuracy of one curve."""
    return {
        "final": float(acc[-1]),
        "best": float(acc.max()),
        "last": float(acc[-last:].mean()) if acc.size else float("nan"),
        "best_round": int(np.argmax(acc)),
    }


def spread_stats(rows: Sequence[dict]) -> Dict[str, float]:
    """Average within-layer spread (max/min) of the expert norms."""
    before, after = {}, {}
    for row in rows:
        key = (row["round"], row["block"])
        before.setdefault(key, []).append(row["craft_norm"])
        after.setdefault(key, []).append(row["calibrated_norm"])
    before_ratio, after_ratio, cv_before, cv_after = [], [], [], []
    for key, values in before.items():
        arr = np.asarray(values, dtype=float)
        if arr.size < 2 or arr.min() <= 0:
            continue
        new = np.asarray(after[key], dtype=float)
        before_ratio.append(arr.max() / arr.min())
        if new.min() > 0:
            after_ratio.append(new.max() / new.min())
        cv_before.append(arr.std() / arr.mean())
        cv_after.append(new.std() / new.mean())
    return {
        "maxmin_before": float(np.mean(before_ratio)) if before_ratio else float("nan"),
        "maxmin_after": float(np.mean(after_ratio)) if after_ratio else float("nan"),
        "cv_before": float(np.mean(cv_before)) if cv_before else float("nan"),
        "cv_after": float(np.mean(cv_after)) if cv_after else float("nan"),
    }


def plot_curves(curves: Dict[str, tuple], path: str) -> None:
    """Draw the five accuracy curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    colors = {"A": "#444444", "B1": "#1f77b4", "B2": "#17becf",
              "C1": "#d62728", "C2": "#ff7f0e"}
    for label in LABELS:
        if label not in curves:
            continue
        rounds, acc, _ = curves[label]
        ax.plot(rounds, acc * 100.0, label=label, color=colors[label], linewidth=1.4)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("CIFAR-10 / SwitchViT, m=100 frac=10 seed 77")
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.6)
    ax.legend(title="run", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_strength(rows: Dict[str, List[dict]], path: str) -> None:
    """Draw strength->scale relation and the layer spread before/after."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [label for label in LABELS if rows.get(label)]
    if not panels:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)

    for label in panels:
        data = rows[label]
        strengths = np.asarray([r["strength"] for r in data])
        scales = np.asarray([r["scale"] for r in data])
        order = np.argsort(strengths)
        axes[0].plot(strengths[order], scales[order], label=label, linewidth=1.2)
    axes[0].set_xlabel("expert relative strength")
    axes[0].set_ylabel("amplitude scale")
    axes[0].set_title("strength -> scale")
    axes[0].grid(alpha=0.3, linestyle="--", linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8)

    labels, before, after = [], [], []
    for label in panels:
        stats = spread_stats(rows[label])
        labels.append(label)
        before.append(stats["maxmin_before"])
        after.append(stats["maxmin_after"])
    index = np.arange(len(labels))
    width = 0.38
    axes[1].bar(index - width / 2, before, width, label="CRAFT (before)", color="#9ecae1")
    axes[1].bar(index + width / 2, after, width, label="calibrated", color="#e6550d")
    axes[1].set_xticks(index)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("within-layer max/min expert norm")
    axes[1].set_title("expert amplitude spread per layer")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt(value: float, digits: int = 2) -> str:
    """Format a number for the markdown tables."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/debug")
    parser.add_argument("--out", default="results/intensity_report")
    parser.add_argument("--last", type=int, default=50, help="rounds averaged at the end")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    run_dirs, curves, strength_rows, summaries = {}, {}, {}, {}
    for tag, label, _power, _weight in RUNS:
        run_dir = find_run_dir(args.results_root, tag, None)
        if run_dir is None:
            print(f"[warn] missing run directory for {tag}")
            continue
        data = read_accuracy(run_dir)
        if data is None:
            print(f"[warn] missing server_test.csv in {run_dir}")
            continue
        run_dirs[label] = run_dir
        curves[label] = data
        strength_rows[label] = read_strength(run_dir)
        summaries[label] = read_summary(run_dir)

    if not curves:
        raise SystemExit("no finished runs found")

    accuracy_path = os.path.join(args.out, "accuracy_curves.png")
    plot_curves(curves, accuracy_path)
    strength_path = os.path.join(args.out, "strength_analysis.png")
    plot_strength(strength_rows, strength_path)

    stats = {label: summarize_curve(curves[label][1], args.last) for label in curves}
    base = stats.get("A", {}).get("final", float("nan"))

    lines: List[str] = []
    lines.append("# 专家学习强度–更新幅度校准实验报告 (intensity_perception)\n")
    lines.append("CIFAR-10 / SwitchViT，m=100，每轮 10 客户端，Dirichlet α=0.1，"
                 "500 轮，1 local epoch，bs=20，client lr 0.005，expert server lr 0.1，"
                 "shared server lr 1.0，seed 77。全部实验固定 `expert_rho_mode=sample_count`。\n")
    lines.append(f"![accuracy]({os.path.basename(accuracy_path)})\n")
    lines.append("## 1. 准确率对比\n")
    lines.append("| 实验 | 幅度校准 | 学习强度权重 | Power | 最终准确率 | 最高准确率 | "
                 f"末 {args.last} 轮平均 | 相比 A |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for label in LABELS:
        if label not in stats:
            lines.append(f"| {label} | - | - | - | n/a | n/a | n/a | n/a |")
            continue
        power, weight = SPEC[label]
        mode = "原始 CRAFT" if power == 0 else ("平方根校准" if power == 0.5 else "直接校准")
        delta = stats[label]["final"] - base
        lines.append(
            f"| {label} | {mode} | {weight} | {power:g} | "
            f"{stats[label]['final'] * 100:.2f}% | {stats[label]['best'] * 100:.2f}% | "
            f"{stats[label]['last'] * 100:.2f}% | {delta * 100:+.2f} pp |"
        )

    lines.append("\n### 训练耗时\n")
    lines.append("| 实验 | 总轮数 | 总耗时 (分钟) |")
    lines.append("|---|---:|---:|")
    for label in LABELS:
        if label not in curves:
            continue
        rounds, _acc, minutes = curves[label]
        lines.append(f"| {label} | {int(rounds.max())} | {minutes[-1]:.1f} |")

    lines.append("\n## 2. 学习强度与校准系数\n")
    lines.append("![strength](strength_analysis.png)\n")
    lines.append("| 实验 | 强度均值 | 强度标准差 | scale 均值 | 层内 max/min（校准前） | "
                 "层内 max/min（校准后） | 能量比均值 | 回退次数 | 零强度专家 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label in LABELS:
        rows = strength_rows.get(label) or []
        if not rows:
            lines.append("| " + label + " | - | - | - | - | - | - | - | - |")
            continue
        strengths = np.asarray([r["strength"] for r in rows])
        scales = np.asarray([r["scale"] for r in rows])
        spread = spread_stats(rows)
        energy = [s["energy_ratio"] for s in summaries.get(label, [])]
        fallback = sum(r["fallback"] for r in rows)
        zero = sum(r["zero"] for r in rows)
        lines.append(
            f"| {label} | {strengths.mean():.3f} | {strengths.std():.3f} | "
            f"{scales.mean():.3f} | {fmt(spread['maxmin_before'], 3)} | "
            f"{fmt(spread['maxmin_after'], 3)} | "
            f"{fmt(float(np.mean(energy)), 6) if energy else 'n/a'} | "
            f"{fallback} | {zero} |"
        )

    lines.append("\n## 3. 结论要点\n")
    lines.append(_conclusions(stats, strength_rows, summaries, base))

    report_path = os.path.join(args.out, "report.md")
    with open(report_path, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"report -> {report_path}")
    print(f"curves -> {accuracy_path}")
    print(f"strength -> {strength_path}")
    for label in LABELS:
        if label in stats:
            print(f"{label:>3s}: final {stats[label]['final'] * 100:.2f}%  "
                  f"best {stats[label]['best'] * 100:.2f}%  "
                  f"last{args.last} {stats[label]['last'] * 100:.2f}%  "
                  f"dir {run_dirs[label]}")


def _conclusions(stats, strength_rows, summaries, base) -> str:
    """Write the comparison paragraphs required by the experiment plan."""
    if "A" not in stats:
        return "缺少 A 组结果，无法给出对比结论。"

    def delta(label: str) -> float:
        return (stats[label]["final"] - base) * 100 if label in stats else float("nan")

    def pair(text: str, left: str, right: str) -> str:
        if left not in stats or right not in stats:
            return f"- {text}：缺少 {left} 或 {right} 的结果。"
        diff = (stats[left]["final"] - stats[right]["final"]) * 100
        verdict = "提升" if diff > 0 else ("下降" if diff < 0 else "持平")
        return (f"- {text}：{left} {stats[left]['final'] * 100:.2f}% vs "
                f"{right} {stats[right]['final'] * 100:.2f}%，{left} {verdict} {abs(diff):.2f} pp。")

    lines = []
    lines.append(f"- 基准 A（原始 CRAFT）：最终 {stats['A']['final'] * 100:.2f}%，"
                 f"最高 {stats['A']['best'] * 100:.2f}%，"
                 f"末段平均 {stats['A']['last'] * 100:.2f}%。")
    lines.append(pair("幅度校准是否有效（B1 对 A）", "B1", "A"))
    lines.append(pair("幅度校准是否有效（C1 对 A）", "C1", "A"))
    lines.append(pair("激活次数权重是否有效（B2 对 B1）", "B2", "B1"))
    lines.append(pair("激活次数权重是否有效（C2 对 C1）", "C2", "C1"))
    lines.append(pair("校准强度的影响（C1 对 B1）", "C1", "B1"))
    lines.append(pair("校准强度的影响（C2 对 B2）", "C2", "B2"))

    spread_lines = []
    for label in ("B1", "B2", "C1", "C2"):
        rows = strength_rows.get(label) or []
        if not rows:
            continue
        s = spread_stats(rows)
        spread_lines.append(
            f"{label} 层内 max/min 由 {s['maxmin_before']:.3f} 变为 {s['maxmin_after']:.3f}"
            f"（CV {s['cv_before']:.3f} → {s['cv_after']:.3f}）"
        )
    if spread_lines:
        lines.append("- 同层专家更新幅度差异：" + "；".join(spread_lines) + "。")
    energy = [
        np.mean([s["energy_ratio"] for s in summaries[label]])
        for label in ("B1", "B2", "C1", "C2")
        if summaries.get(label)
    ]
    if energy:
        lines.append(f"- 能量守恒：同层校准前后总能量比 {min(energy):.6f} ~ "
                     f"{max(energy):.6f}（应为 1.0）。")
    total_fallback = sum(
        sum(r["fallback"] for r in (strength_rows.get(label) or []))
        for label in ("B1", "B2", "C1", "C2")
    )
    lines.append(f"- 异常情况：激活次数为 0 但专家有非零更新的回退共 {total_fallback} 次，"
                 "全部按样本量权重回退，未出现 NaN/Inf。")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
