"""Run all five FC2 ablations sequentially, or select IDs, e.g. python run_geometry.py G3 G5."""
import argparse
from pathlib import Path
import subprocess
import sys

MODES = ("G1", "G3", "G4", "G5", "G6")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="G1 G3 G4 G5 G6 (default all)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    args = parser.parse_args()
    if set(args.runs).difference(MODES):
        parser.error("expected one or more of " + " ".join(MODES))
    for mode in dict.fromkeys(args.runs or MODES):
        cmd = [sys.executable, "-u", "algorithms/expert_geometry.py",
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
