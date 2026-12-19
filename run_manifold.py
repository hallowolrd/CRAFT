"""Launch the ten R5-R7 experiments sequentially or print independent commands."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODES = ("R5-A", "R5-B", "R5-C", "R5-D", "R6-B", "R6-C", "R6-D", "R7-A", "R7-B", "R7-C")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help=", ".join(MODES))
    parser.add_argument("--all", action="store_true", help="Run all ten (default)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--T", type=int, default=500)
    parser.add_argument("--output-dir")
    parser.add_argument("--r5c-replay", help="Explicit R5-C manifold.csv for R5-D")
    args = parser.parse_args()
    if args.all and args.runs or set(args.runs).difference(MODES):
        parser.error("Choose --all or explicit IDs from " + ", ".join(MODES))
    runs = list(dict.fromkeys(args.runs or MODES))
    if args.r5c_replay and "R5-D" not in runs:
        parser.error("--r5c-replay requires R5-D")
    output = args.output_dir or f"outputs/manifold_s{args.seed}_T{args.T}"
    replay = args.r5c_replay
    for index, mode in enumerate(runs):
        cmd = [sys.executable, "-u", "algorithms/expert_manifold.py",
               "--manifold_mode", mode, "--run_name", mode.replace("-", "_"),
               "--cfg", "cfgs/cifar10_switch_vit_unified.yaml",
               "--m", "200", "--frac", "20", "--T", str(args.T), "--seed", str(args.seed),
               "--server_lr", "0.1", "--shared_server_lr", "1.0",
               "--expert_rho_mode", "sample_count", "--expert_diagnostics", "false",
               "--output_dir", output]
        if mode == "R5-D" and replay:
            cmd.extend(["--r5c_replay", replay])
        print(shlex.join(cmd), flush=True)
        if args.dry_run:
            continue
        # Respect the framework's versioned directories. Never guess among concurrent jobs.
        capture = mode == "R5-C" and "R5-D" in runs[index+1:] and not replay
        if capture:
            before = set((ROOT / output).glob("R5_C*/manifold.csv"))
        subprocess.run(cmd, cwd=ROOT, check=True)
        if capture:
            created = set((ROOT / output).glob("R5_C*/manifold.csv")) - before
            if len(created) != 1:
                raise RuntimeError("Cannot identify the new R5-C run. Supply --r5c-replay.")
            replay = str(created.pop())


if __name__ == "__main__":
    main()

