"""Launch S1-S4, A1-A2, P1-P3 and E1-E3 sequentially, or print independent commands."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PRIORITY = ("E2", "S4", "S1", "A1", "E1", "E3")
MODES = PRIORITY + ("S2", "S3", "A2", "P1", "P2", "P3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Explicit IDs in execution order")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="All twelve (default)")
    group.add_argument("--priority", action="store_true", help=", ".join(PRIORITY))
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--T", type=int, default=500)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.runs and (args.all or args.priority):
        parser.error("Choose a suite or explicit IDs")
    if set(args.runs).difference(MODES) or args.T < 0:
        parser.error("Use nonnegative T and IDs from " + ", ".join(MODES))
    output = args.output_dir or f"outputs/sensitivity_s{args.seed}_T{args.T}"
    for mode in dict.fromkeys(args.runs or (PRIORITY if args.priority else MODES)):
        cmd = [sys.executable, "-u", "algorithms/expert_sensitivity.py",
               "--sensitivity_mode", mode, "--run_name", mode,
               "--cfg", "cfgs/cifar10_switch_vit_unified.yaml",
               "--m", "200", "--frac", "20", "--T", str(args.T), "--seed", str(args.seed),
               "--server_lr", "0.1", "--shared_server_lr", "1.0",
               "--expert_rho_mode", "sample_count", "--expert_diagnostics", "false",
               "--output_dir", output]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
