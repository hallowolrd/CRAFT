"""Print or sequentially run legacy R5 defaults or the manifold14 and manifold11 sweeps."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULTS = ("R5-B", "R5-C")
PRESETS = {
    **{f"A{i}": ("R5-C", a, 10, .9)
       for i, a in enumerate((.35, .40, .45, .50, .60), 6)},
    **{f"L{i}": ("R5-C", .30, w, .9)
       for i, w in enumerate((1, 2, 3, 5, 20), 1)},
    "D1": ("R5-B", .30, 10, 1.),
    **{mode: (mode, .30, 10, .9) for mode in ("D2", "D3", "D4")},
}
PRESETS11 = {
    "S1": ("R5-B", .35, 1, 1.),
    "S2": ("R5-B", .35, 2, 1.),
    "S3": ("R5-B", .35, 3, 1.),
    "S4": ("R5-C", .35, 3, .9),
    "S5": ("R5-B", .35, 5, 1.),
    "S6": ("R5-B", .45, 3, 1.),
    "S7": ("R5-B", .35, 10, 1.),
    **{mode: (mode, .35, 10, .9) for mode in ("M1", "M2", "M3", "M4")},
}
SUITES = {"manifold14": PRESETS, "manifold11": PRESETS11}
ALL_RUNS = {**PRESETS, **PRESETS11}
MODES = DEFAULTS + ("D2", "D3", "D4", "M1", "M2", "M3", "M4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help=", ".join((*DEFAULTS, *ALL_RUNS)))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Run both original R5 defaults")
    group.add_argument("--suite", choices=tuple(SUITES))
    parser.add_argument("--angle-replay", type=Path, help="A5 manifold.csv for D3/D4")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--T", type=int, default=500)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.runs and (args.all or args.suite):
        parser.error("Choose explicit IDs, --all or a single --suite")
    runs = list(dict.fromkeys(args.runs or SUITES.get(args.suite, DEFAULTS)))
    unknown = set(runs).difference(DEFAULTS, ALL_RUNS)
    if unknown:
        parser.error(f"Unknown runs: {sorted(unknown)}")
    needs_replay = bool({"D3", "D4"}.intersection(runs))
    if args.angle_replay and not needs_replay:
        parser.error("--angle-replay only applies to D3 and D4")
    replay = (args.angle_replay or
              ROOT / f"outputs/manifold12_s{args.seed}_T{args.T}/A5/manifold.csv").resolve()
    if needs_replay and not args.dry_run:
        if not replay.is_file():
            parser.error(f"Missing A5 schedule: {replay}. Specify --angle-replay.")
        # Fail before launching any of the long jobs. The training entry also
        # validates against the actual model's groups, including direct calls.
        sys.path.insert(0, str(ROOT / "algorithms"))
        from expert_manifold import read_schedule
        keys = [f"blocks.{b}.ffn.experts.{e}.fc{fc}"
                for b in (1, 3, 5) for e in range(4) for fc in (1, 2)]
        read_schedule(replay, keys, args.T + 1, args.seed, .30)
    for run in runs:
        mode, cap, window, decay = ALL_RUNS.get(run, (run, .1, 10, 1. if run == "R5-B" else .9))
        prefix = next((name for name, spec in SUITES.items() if run in spec), "manifold")
        output = args.output_dir or f"outputs/{prefix}_s{args.seed}_T{args.T}"
        cmd = [sys.executable, "-u", "algorithms/expert_manifold.py",
               "--manifold_mode", mode, "--run_name", run.replace("-", "_"),
               "--max_angle", str(cap), "--history_window", str(window),
               "--memory_decay", str(decay),
               "--cfg", "cfgs/cifar10_switch_vit_unified.yaml",
               "--m", "200", "--frac", "20", "--T", str(args.T), "--seed", str(args.seed),
               "--server_lr", "0.1", "--shared_server_lr", "1.0",
               "--expert_rho_mode", "sample_count", "--output_dir", output]
        if run in ("D3", "D4"):
            cmd.extend(["--angle_replay", str(replay)])
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
