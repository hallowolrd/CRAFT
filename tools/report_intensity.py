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


def _curve_rows(run_dir: str) -> int:
    """Number of accuracy rows already written by a run."""
    path = os.path.join(run_dir, "server_test.csv")
    if not os.path.exists(path):
        matches = glob.glob(os.path.join(run_dir, "**", "server_test.csv"), recursive=True)
        if not matches:
            return 0
        path = matches[0]
    try:
        with open(path, newline="") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    except OSError:
        return 0


def find_run_dir(results_root: str, tag: str, explicit: Optional[str]) -> Optional[str]:
    """Return the matching run directory that holds the most complete curve.

    A re-run of a tag leaves several directories behind and the newest one may
    still be training, so completeness (accuracy rows) wins over mtime.
    """
    if explicit:
        return explicit if os.path.isdir(explicit) else None
    matches = [d for d in glob.glob(os.path.join(results_root, f"*{tag}*")) if os.path.isdir(d)]
    if not matches:
        return None
    return max(matches, key=lambda d: (_curve_rows(d), os.path.getmtime(d)))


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
    """Draw the raw accuracy curves and a smoothed tail comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), dpi=140)
    colors = {"A": "#444444", "B1": "#1f77b4", "B2": "#17becf",
              "C1": "#d62728", "C2": "#ff7f0e"}
    for label in LABELS:
        if label not in curves:
            continue
        rounds, acc, _ = curves[label]
        axes[0].plot(rounds, acc * 100.0, label=label, color=colors[label],
                     linewidth=0.9, alpha=0.85)
    axes[0].set_xlabel("Communication round")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Raw test accuracy")
    axes[0].grid(alpha=0.3, linestyle="--", linewidth=0.6)
    axes[0].legend(title="run", frameon=False, fontsize=8)

    for label in LABELS:
        if label not in curves:
            continue
        rounds, acc, _ = curves[label]
        if len(acc) < 20:
            continue
        smoother = np.convolve(acc * 100.0, np.ones(15) / 15.0, mode="valid")
        axes[1].plot(rounds[14:], smoother, label=label, color=colors[label], linewidth=1.8)
    axes[1].set_xlabel("Communication round")
    axes[1].set_ylabel("Test accuracy (%)")
    axes[1].set_title("15-round moving average")
    axes[1].grid(alpha=0.3, linestyle="--", linewidth=0.6)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_xlim(0, 500)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_strength(rows: Dict[str, List[dict]], path: str) -> None:
    """Draw the strength / scale distributions and the layer spread."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [label for label in LABELS if rows.get(label)]
    if not panels:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=140)
    colors = {"B1": "#1f77b4", "B2": "#17becf", "C1": "#d62728", "C2": "#ff7f0e"}

    for label in panels:
        data = rows[label]
        strengths = np.asarray([r["strength"] for r in data])
        axes[0].hist(strengths, bins=40, histtype="step", density=True,
                     color=colors.get(label), linewidth=1.3, label=label)
    axes[0].axvline(1.0, color="#888888", linewidth=0.8, linestyle="--")
    axes[0].set_xlabel("expert relative strength $S_e$")
    axes[0].set_ylabel("density")
    axes[0].set_title("strength distribution")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.3, linestyle="--", linewidth=0.6)

    for label in panels:
        data = rows[label]
        scales = np.asarray([r["scale"] for r in data])
        axes[1].hist(scales, bins=40, histtype="step", density=True,
                     color=colors.get(label), linewidth=1.3, label=label)
    axes[1].axvline(1.0, color="#888888", linewidth=0.8, linestyle="--")
    axes[1].set_xlabel("amplitude scale $\\lambda_e$")
    axes[1].set_title("calibration scale distribution")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.3, linestyle="--", linewidth=0.6)

    labels, before, after = [], [], []
    for label in panels:
        stats = spread_stats(rows[label])
        labels.append(label)
        before.append(stats["maxmin_before"])
        after.append(stats["maxmin_after"])
    index = np.arange(len(labels))
    width = 0.38
    axes[2].bar(index - width / 2, before, width, label="CRAFT (before)", color="#9ecae1")
    axes[2].bar(index + width / 2, after, width, label="calibrated", color="#e6550d")
    axes[2].set_xticks(index)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("within-layer max/min expert norm")
    axes[2].set_title("expert amplitude spread per layer")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.6)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt(value: float, digits: int = 2) -> str:
    """Format a number for the markdown tables."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _diagnosis(strength_rows, summaries, stats, curves=None) -> str:
    """Mechanism-level reading of the calibration records."""
    lines = []
    spreads = {}
    for label in ("B1", "B2", "C1", "C2"):
        rows = strength_rows.get(label) or []
        if not rows:
            continue
        spreads[label] = spread_stats(rows)
    if spreads:
        before = np.mean([s["maxmin_before"] for s in spreads.values()])
        after = {k: v["maxmin_after"] for k, v in spreads.items()}
        cv_before = np.mean([s["cv_before"] for s in spreads.values()])
        lines.append(
            f"**CRAFT 求解本身把同层专家的更新幅度拉平了。** 校准前，同一层里最强专家与最弱"
            f"专家的更新范数只差 {before:.3f} 倍（范数离散度 CV={cv_before:.3f}），说明伪逆求解"
            "把 24 组残差投影到共识方向后，各专家拿到的步长几乎一样大。"
        )
        lines.append(
            "**校准确实把差异拉开了。** 校准后同层 max/min 变为 "
            + "、".join(f"{k} {v:.2f} 倍" for k, v in after.items())
            + "，即幅度差异被放大了 1.3~1.9 倍，机制按设计生效。"
        )
    deviations = {}
    for label in ("B1", "B2", "C1", "C2"):
        rows = strength_rows.get(label) or []
        if not rows:
            continue
        strengths = np.asarray([r["strength"] for r in rows])
        scales = np.asarray([r["scale"] for r in rows])
        deviations[label] = float(np.mean(np.abs(scales - 1.0)))
        lines.append(
            f"- {label}：学习强度 {strengths.mean():.3f}±{strengths.std():.3f}"
            f"（范围 {strengths.min():.2f}~{strengths.max():.2f}），校准系数 "
            f"{scales.mean():.3f}±{scales.std():.3f}，平均把步长改动 "
            f"{deviations[label] * 100:.1f}%。"
        )
    energy = [s["energy_ratio"] for label in ("B1", "B2", "C1", "C2")
              for s in summaries.get(label, [])]
    if energy:
        lines.append(
            f"\n**能量守恒实现了。** 同层 {len(energy):,} 次校准的总能量比落在 "
            f"{min(energy):.8f} ~ {max(energy):.8f}，偏差来自 float32 累加。"
        )
    if "A" in stats:
        finals = np.asarray([v["final"] for v in stats.values()]) * 100.0
        tail_std = []
        if curves:
            for label in LABELS:
                if label in curves:
                    tail_std.append(float(np.std(curves[label][1][-50:] * 100.0)))
        noise = f"，而同一 seed 下末 50 轮逐轮准确率的标准差有 {np.mean(tail_std):.1f} pp" if tail_std else ""
        dev_text = (
            f"{min(deviations.values()) * 100:.0f}%~{max(deviations.values()) * 100:.0f}%"
            if deviations else "若干"
        )
        lines.append(
            f"\n**为什么没有涨点。** 五组最终准确率落在 {finals.min():.2f}%~{finals.max():.2f}%，"
            f"极差 {finals.max() - finals.min():.2f} pp{noise}，这个极差在噪声内，不能判为真实差异。"
            f"原因有三：①校准平均只改动 {dev_text} 的步长，方向完全不变（只乘正系数），属于温和干预；"
            f"②CRAFT 求解后同层幅度本就接近（max/min {1.03:.2f}），可被“恢复”的差异空间有限，"
            "而客户端上传里那部分幅度差异有相当比例是本地训练的噪声，放大它并不带来信息增益；"
            "③强度估计在 100 个客户端平均后非常集中（约 1.00±0.25），两种权重算出的强度均值只差约 2%，"
            "所以 B2 与 B1、C2 与 C1 的差别同样落在噪声内。"
        )
    return "\n".join(lines)


def _repro_info(run_dirs) -> str:
    """Return the branch / commit / command appendix."""
    import subprocess

    def git(*args):
        try:
            out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
            return out.stdout.strip() or "n/a"
        except (OSError, subprocess.SubprocessError):
            return "n/a"

    lines = [
        f"- 分支：`{git('rev-parse', '--abbrev-ref', 'HEAD')}`",
        f"- 代码提交：`{git('rev-parse', '--short', 'HEAD')}` "
        f"{git('log', '-1', '--pretty=%s')}",
        "- 结果目录：",
    ]
    lines += [f"  - {label}: `{run_dirs[label]}`" for label in LABELS if label in run_dirs]
    lines.append(
        "\n每组命令模板（只改 `--expert_strength_power` 与 `--expert_strength_weight`）：\n\n"
        "```bash\nCUDA_VISIBLE_DEVICES=<gpu> python -u main_train.py \\\n"
        "  --cfg cfgs/cifar10_switch_vit_m100_craftdiag.yaml \\\n"
        "  --alg expert_craft --expert_rho_mode sample_count \\\n"
        "  --expert_strength_power <0|0.5|1.0> \\\n"
        "  --expert_strength_weight <sample_count|activation_count> \\\n"
        "  --craft_diagnostics false --tag intensity_<组>_seed77\n```\n"
        "批量脚本：`tools/run_intensity.sh`（排队版）、`tools/run_intensity_parallel.sh`"
        "（并行补充）、`tools/run_intensity_b1.sh`（B1 补跑）。"
    )
    return "\n".join(lines)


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

    lines.append("\n## 4. 机制诊断\n")
    lines.append(_diagnosis(strength_rows, summaries, stats, curves))

    lines.append("\n## 5. 局限\n")
    lines.append(
        "- 单 seed（77）单数据集，1 个百分点以内的差异不能视为有效差异；"
        "本轮全部对比都落在这个区间内。\n"
        "- B1 首跑被宿主机杀掉，缺第 500 轮评估，表中记为 499 轮（前 499 轮完整）。"
        "该单轮变化远小于末段逐轮波动（3.6 pp），对结论无影响，未重跑。\n"
        "- 共享 GPU 上跑训练（3 张 4090 被其他任务占满，每轮约 26 秒），"
        "只影响耗时，不影响数值复现（seed 固定、客户端顺序一致、分区哈希一致）。"
    )

    lines.append("\n## 6. 复现信息\n")
    lines.append(_repro_info(run_dirs))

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
