"""Run the original G suite by default. Use --extra for R1-R4 and G2, or --all for both."""
import argparse
from pathlib import Path
import subprocess
import sys

MODES = ("G1", "G3", "G4", "G5", "G6")
EXTRA = ("R1", "R2", "R3", "R4", "G2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Explicit experiment IDs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extra", action="store_true", help="Only the five new experiments")
    group.add_argument("--all", action="store_true", help="All ten experiments")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    args = parser.parse_args()
    if args.runs and (args.extra or args.all):
        parser.error("choose explicit IDs or a suite flag")
    if set(args.runs).difference(MODES + EXTRA):
        parser.error("expected one or more of " + " ".join(MODES + EXTRA))
    suite = MODES + EXTRA if args.all else EXTRA if args.extra else MODES
    for mode in dict.fromkeys(args.runs or suite):
        entry = "expert_riemannian" if mode in EXTRA else "expert_geometry"
        cmd = [sys.executable, "-u", f"algorithms/{entry}.py",
               "--geometry_mode", mode, "--run_name", mode,
               "--cfg", "cfgs/cifar10_switch_vit_unified.yaml",
               "--m", "200", "--frac", "20", "--T", "500", "--seed", "77",
               "--server_lr", "0.1", "--shared_server_lr", "1.0",
               "--expert_rho_mode", "sample_count", "--expert_diagnostics", "false",
               "--output_dir", "outputs/geometry_s77_T500"]
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=Path(__file__).resolve().parent, check=True)


if __name__ == "__main__":
    main()
