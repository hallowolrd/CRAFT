"""Run R5-B and R5-C sequentially, or print independent commands."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODES = ("R5-B", "R5-C")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help=", ".join(MODES))
    parser.add_argument("--all", action="store_true", help="Run both modes (default)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--T", type=int, default=500)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.all and args.runs or set(args.runs).difference(MODES):
        parser.error("Choose --all or explicit IDs from " + ", ".join(MODES))
    runs = list(dict.fromkeys(args.runs or MODES))
    output = args.output_dir or f"outputs/manifold_s{args.seed}_T{args.T}"
    for mode in runs:
        cmd = [sys.executable, "-u", "algorithms/expert_manifold.py",
               "--manifold_mode", mode, "--run_name", mode.replace("-", "_"),
               "--cfg", "cfgs/cifar10_switch_vit_unified.yaml",
               "--m", "200", "--frac", "20", "--T", str(args.T), "--seed", str(args.seed),
               "--server_lr", "0.1", "--shared_server_lr", "1.0",
               "--expert_rho_mode", "sample_count",
               "--output_dir", output]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
