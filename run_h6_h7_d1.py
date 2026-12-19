"""Run H6, H7 and D1 sequentially, or pass a subset such as D1."""
import argparse
from pathlib import Path
import subprocess
import sys

RUNS = {
    "H6": ["algorithms/expert_history.py", "--history_mode", "matched"],
    "H7": ["algorithms/expert_history.py", "--history_mode", "random_null"],
    "D1": ["diagnostics/probe_functional.py", "--diag_every", "10", "--diag_images", "64"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="H6 H7 D1 (default all)")
    args = parser.parse_args()
    if set(args.runs) - RUNS.keys():
        parser.error("expected H6, H7 or D1")
    for name in dict.fromkeys(args.runs or RUNS):
        cmd = [sys.executable, "-u", *RUNS[name],
               "--cfg", "cfgs/cifar10_switch_vit_unified.yaml",
               "--m", "200", "--frac", "20", "--seed", "77", "--T", "500",
               "--server_lr", "0.1", "--shared_server_lr", "1.0",
               "--expert_rho_mode", "sample_count", "--expert_diagnostics", "false",
               "--output_dir", "outputs/h6_h7_d1_s77_T500", "--run_name", name]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=Path(__file__).resolve().parent, check=True)


if __name__ == "__main__":
    main()
