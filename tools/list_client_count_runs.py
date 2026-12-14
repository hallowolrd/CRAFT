"""List the round budget and final accuracy of the client-count ablation runs."""

import csv
import glob
import os
import re
import sys

ROOT = "/home/hmw/Project/CRAFT/results"
GROUPS = [
    ("1000/100", "cifar10_switchvit_*fedavg_dispatch_500*"),
    ("1000/100", "cifar10_switchvit_official*"),
    ("500/50", "cifar10_switchvit_m500*"),
    ("300/30", "cifar10_switchvit_m300*"),
    ("200/20", "cifar10_switchvit_m200*"),
    ("100/10", "cifar10_switchvit_m100_f10*"),
    ("100/50", "cifar10_switchvit_m100/*"),
    ("50/50", "cifar10_switchvit_n50*"),
    ("20/20", "cifar10_switchvit_n20*"),
    ("10/10", "cifar10_switchvit_n10*"),
]


def main():
    seen = set()
    for label, pattern in GROUPS:
        for directory in sorted(glob.glob(os.path.join(ROOT, pattern))):
            for path in glob.glob(os.path.join(directory, "**", "server_test.csv"), recursive=True):
                run_dir = os.path.dirname(path)
                if run_dir in seen:
                    continue
                seen.add(run_dir)
                cfg = os.path.join(run_dir, "config.yaml")
                budget = "?"
                alg = "?"
                if os.path.exists(cfg):
                    text = open(cfg).read()
                    match = re.search(r"^T:\s*(\d+)", text, re.M)
                    budget = match.group(1) if match else "?"
                    match = re.search(r"^alg:\s*(\S+)", text, re.M)
                    alg = match.group(1) if match else "?"
                rows = [r for r in csv.DictReader(open(path)) if r["phase"] != "init"]
                if not rows:
                    continue
                last = rows[-1]
                print(
                    f"{label:>9s} | cfg T={budget:>4s} | 实际跑到 r{last['round']:>4s} | "
                    f"acc {float(last['test_accuracy']) * 100:6.2f}% | {alg:<12s} | {run_dir.replace(ROOT + '/', '')}"
                )


if __name__ == "__main__":
    main()
