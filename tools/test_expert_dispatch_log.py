"""Checks for the per-round per-expert dispatch logging.

Run from the repository root:: 

    PYTHONPATH=. python tools/test_expert_dispatch_log.py

Every case builds a fake ``res_clients`` payload, so no GPU or dataset is needed.
"""

import csv
import logging
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.expert_dispatch_log import CLIENT_COLUMNS, GLOBAL_COLUMNS, DispatchLogger
from fed.switch_vit import MoEFFN

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"[PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f"  {detail}" if detail else ""))


def make_cfg(root, enabled=True):
    return SimpleNamespace(dir_res=root, log_expert_dispatch=enabled)


def make_dataset(sample_counts):
    train = {cid: list(range(n)) for cid, n in sample_counts.items()}
    return {"split_dict": {"train": train}}


def make_round(selected, counts, samples):
    return {
        "selected_clients": list(selected),
        "expert_token_counts": counts,
        "models": {},
        "sample_counts_debug": samples,
    }


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def run_case_1(root):
    cfg = make_cfg(root)
    log = logging.getLogger("case1")
    log.setLevel(logging.INFO)
    cap = Capture()
    log.addHandler(cap)
    logger = DispatchLogger(cfg, log, make_dataset({0: 100, 1: 50, 2: 200}))

    counts = {
        0: {1: [10, 20, 30, 40]},
        1: {1: [5, 5, 5, 5]},
        2: {1: [0, 0, 0, 100]},
    }
    back = logger.record(3, make_round([0, 1, 2], counts, {}))

    rows = read_csv(cfg.dir_res + "/expert_dispatch.csv")
    check("[1] header is exactly GLOBAL_COLUMNS", list(rows[0].keys()) == GLOBAL_COLUMNS)
    check("[1] one row per (block, expert)", len(rows) == 4, f"rows={len(rows)}")

    tokens = [int(r["tokens"]) for r in rows]
    check("[1] pooled token counts", tokens == [15, 25, 35, 145], f"{tokens}")
    check("[1] block total is the sum", all(int(r["block_tokens"]) == 220 for r in rows))
    shares = [float(r["share"]) for r in rows]
    check("[1] shares sum to 1", abs(sum(shares) - 1.0) < 1e-6, f"sum={sum(shares):.6f}")
    check("[1] block1 return value", back == [15, 25, 35, 145], f"{back}")

    using = [int(r["clients_using"]) for r in rows]
    check("[2] clients_using counts only non-zero clients", using == [2, 2, 2, 3], f"{using}")
    top1 = [(r["top1_client"], float(r["top1_share"])) for r in rows]
    check(
        "[2] top1 client and share",
        top1[0][0] == "0"
        and abs(top1[0][1] - 10 / 15) < 1e-6
        and top1[3][0] == "2"
        and abs(top1[3][1] - 100 / 145) < 1e-6,
        f"e0={top1[0]} e3={top1[3]}",
    )
    e0 = rows[0]
    check(
        "[2] per-client mean/std/min/max on used clients",
        abs(float(e0["per_client_mean"]) - 7.5) < 1e-6
        and abs(float(e0["per_client_std"]) - 2.5) < 1e-6
        and int(e0["per_client_min"]) == 5
        and int(e0["per_client_max"]) == 10,
        f"mean={e0['per_client_mean']} std={e0['per_client_std']}",
    )
    check("[2] active_clients is the selection size", all(int(r["active_clients"]) == 3 for r in rows))

    detail = read_csv(cfg.dir_res + "/expert_dispatch_clients.csv")
    check("[3] detail header is exactly CLIENT_COLUMNS", list(detail[0].keys()) == CLIENT_COLUMNS)
    check("[3] detail rows = clients x experts", len(detail) == 12, f"rows={len(detail)}")
    c0e3 = [r for r in detail if r["client"] == "0" and r["expert"] == "3"][0]
    check("[3] per-client tokens", int(c0e3["tokens"]) == 40)
    check("[3] client block total", int(c0e3["client_block_tokens"]) == 100)
    check("[3] freq_in_client", abs(float(c0e3["freq_in_client"]) - 0.4) < 1e-6)
    check("[3] sample_count carried through", int(c0e3["sample_count"]) == 100)
    check("[3] tokens_per_sample", abs(float(c0e3["tokens_per_sample"]) - 0.4) < 1e-6)
    c2e0 = [r for r in detail if r["client"] == "2" and r["expert"] == "0"][0]
    check("[3] zero-token client still recorded", int(c2e0["tokens"]) == 0 and float(c2e0["freq_in_client"]) == 0.0)

    text = "\n".join(cap.lines)
    check(
        "[4] log line carries every expert count",
        "b1[" in text and "     15" in text and "    145" in text and "active 3" in text,
        text.strip().split("\n")[-1],
    )

    # A second round appends instead of overwriting.
    logger.record(4, make_round([0, 1, 2], counts, {}))
    rows2 = read_csv(cfg.dir_res + "/expert_dispatch.csv")
    detail2 = read_csv(cfg.dir_res + "/expert_dispatch_clients.csv")
    check("[5] second round appends (pooled)", len(rows2) == 8, f"rows={len(rows2)}")
    check("[5] second round appends (detail)", len(detail2) == 24, f"rows={len(detail2)}")
    with open(cfg.dir_res + "/expert_dispatch.csv", newline="") as handle:
        header_hits = sum(1 for line in handle if line.startswith("round,"))
    check("[5] header written exactly once", header_hits == 1, f"hits={header_hits}")
    check("[5] rounds_written counts rounds", logger.rounds_written == 2)


def run_case_2(root):
    cfg = make_cfg(root, enabled=False)
    log = logging.getLogger("case2")
    logger = DispatchLogger(cfg, log, make_dataset({0: 10}))
    out = logger.record(1, make_round([0], {0: {1: [1, 1, 1, 1]}}, {}))
    exists = os.path.exists(cfg.dir_res + "/expert_dispatch.csv")
    check("[6] disabled: no file created", not exists)
    check("[6] disabled: record returns None", out is None)
    check("[6] disabled: rounds_written stays 0", logger.rounds_written == 0)


def run_case_3(root):
    cfg = make_cfg(root)
    log = logging.getLogger("case3")
    logger = DispatchLogger(cfg, log, make_dataset({0: 10}))
    check("[7] empty payload is skipped", logger.record(1, {"selected_clients": [0]}) is None)
    check("[7] empty count dict is skipped", logger.record(2, make_round([0], {}, {})) is None)
    check(
        "[7] skipped rounds leave the table empty",
        os.path.getsize(cfg.dir_res + "/expert_dispatch.csv") == 0,
        f"size={os.path.getsize(cfg.dir_res + '/expert_dispatch.csv')}",
    )

    counts = {0: {1: [0, 0, 0, 0]}}
    logger.record(3, make_round([0], counts, {}))
    rows = read_csv(cfg.dir_res + "/expert_dispatch.csv")
    check("[7] all-zero counts give zero shares, no crash", all(r["share"] == "" for r in rows))
    check("[7] all-zero counts give empty top1", all(r["top1_client"] == "" for r in rows))


def run_case_4(root):
    cfg = make_cfg(root)
    log = logging.getLogger("case4")
    logger = DispatchLogger(cfg, log, make_dataset({0: 100, 1: 100}))
    payload = make_round([0, 1], {0: {1: [4, 4, 4, 4]}, 1: {1: [1, 1, 1, 1]}}, {})
    import copy

    snapshot = copy.deepcopy(payload["expert_token_counts"])
    logger.record(1, payload)
    check("[8] record is read-only", payload["expert_token_counts"] == snapshot)


def run_case_5(root):
    """The occupancy counter itself: top-2 over 4 experts must sum to 2 x tokens."""
    torch.manual_seed(0)
    moe = MoEFFN(dim=16, hidden_dim=32, num_experts=4, top_k=2)
    x = torch.randn(3, 7, 16)

    moe.collect_dispatch_counts = False
    moe(x)
    check("[9] counting is off by default", sum(moe.expert_dispatch_counts) == 0)

    moe.collect_dispatch_counts = True
    moe.reset_dispatch_counts()
    moe(x)
    total = sum(moe.expert_dispatch_counts)
    check("[9] total dispatch = top_k x tokens", total == 2 * 21, f"total={total} tokens=21")
    check("[9] every expert counter is non-negative", all(v >= 0 for v in moe.expert_dispatch_counts))

    moe.reset_dispatch_counts()
    check("[9] reset clears the counters", sum(moe.expert_dispatch_counts) == 0)

    moe(x)
    moe(x)
    check("[9] counters accumulate across batches", sum(moe.expert_dispatch_counts) == 4 * 21)


def main():
    roots = []
    try:
        for case in (run_case_1, run_case_2, run_case_3, run_case_4, run_case_5):
            root = tempfile.mkdtemp(prefix="dispatch_")
            roots.append(root)
            case(root)
    finally:
        for root in roots:
            shutil.rmtree(root, ignore_errors=True)
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
