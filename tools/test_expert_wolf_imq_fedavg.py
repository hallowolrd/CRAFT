"""Acceptance checks for expert_wolf_imq_fedavg (WoLF-IMQ gated expert weights).

Run from the repository root::

    python tools/test_expert_wolf_imq_fedavg.py
"""

import os
import sys
import tempfile

import numpy as np
import torch
from omegaconf import OmegaConf

from fed.expert_act_fedavg import EXPERT_PARAM_PATTERN
from fed.expert_wolf_imq_fedavg import STATS_COLUMNS, ExpertWoLFIMQFedAvg
from fed.server import Server

FAILS = []
LAYERS = (1, 3, 5)
NUM_EXPERTS = 4
EXPERT_PARAMS = 6_306_816
SHARED_PARAMS = 3_197_462
EXPERT_SLOTS = 12


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def make_cfg(dir_res):
    base = OmegaConf.load("utils/config.yaml")
    over = OmegaConf.load("cfgs/cifar10_switch_vit_official.yaml")
    cfg = OmegaConf.merge(base, over)
    cfg.device = "cpu"
    cfg.dir_res = dir_res
    cfg.alg = "expert_wolf_imq_fedavg"
    cfg.server_lr = 1.0
    cfg.wolf_beta = 0.9
    cfg.wolf_imq_c = 0.1
    cfg.num_classes = 10  # normally injected by the dataset initializer
    return cfg


def build_clients(base_state, rho, seed=0):
    torch.manual_seed(seed)
    clients = {}
    for cid in rho:
        state = {}
        for name, value in base_state.items():
            if value.is_floating_point():
                state[name] = value + torch.randn_like(value) * 0.05
            else:
                state[name] = value.clone()
        clients[cid] = state
    return clients


def restore(server, base_state):
    server.model.load_state_dict({n: v.clone() for n, v in base_state.items()})
    server.state = server.model.state_dict()


def clone_state(server):
    return {n: v.clone() for n, v in server.state.items()}


def run_fedavg(server, base_state, clients, rho):
    restore(server, base_state)
    server.cfg.rho = dict(rho)
    res = {"models": clients, "selected_clients": list(rho)}
    server._aggregate_fedavg(res)
    return clone_state(server)


def aggregate_wolf(server, algo, clients, rho, counts, selected=None):
    server.cfg.rho = dict(rho)
    res = {
        "models": clients,
        "selected_clients": list(selected if selected is not None else rho),
        "expert_token_counts": counts,
    }
    algo.aggregate(server, res)
    return clone_state(server)


def split_diff(a, b):
    """Return (max |Δ| on shared tensors, max |Δ| on expert tensors)."""
    shared = 0.0
    expert = 0.0
    for name in a:
        if not a[name].is_floating_point():
            continue
        diff = float((a[name] - b[name]).abs().max())
        if EXPERT_PARAM_PATTERN.match(name):
            expert = max(expert, diff)
        else:
            shared = max(shared, diff)
    return shared, expert


def read_csv(path):
    import csv

    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def read_header(path):
    import csv

    with open(path, newline="") as handle:
        return next(csv.reader(handle))


def main():
    root = tempfile.mkdtemp(prefix="wolf_imq_test_")
    server = Server(make_cfg(None))
    base_state = clone_state(server)
    rho = {0: 100, 1: 200, 2: 400}
    clients = build_clients(base_state, rho)

    # ------------------------------------------------------------------ [1]
    # No client has any history yet -> every q is 1 -> expert weights collapse to
    # the sample weights, so the whole aggregate equals plain sample-weighted
    # FedAvg even though the dispatch counts are wildly unequal.
    case1 = make_cfg(os.path.join(root, "case1"))
    wild = {
        0: {layer: [999, 1, 1, 1] for layer in LAYERS},
        1: {layer: [1, 1, 1, 1] for layer in LAYERS},
        2: {layer: [1, 1, 999, 1] for layer in LAYERS},
    }
    fed = run_fedavg(server, base_state, clients, rho)
    algo = ExpertWoLFIMQFedAvg(case1, server.model)
    wolf = aggregate_wolf(server, algo, clients, rho, wild)
    d_shared, d_expert = split_diff(fed, wolf)
    check(
        "[1] no history -> identical to FedAvg despite unequal counts",
        max(d_shared, d_expert) < 1e-6,
        f"shared {d_shared:.3e}, expert {d_expert:.3e}, ema entries {len(algo.ema)}",
    )

    # ------------------------------------------------------------------ [1b]
    check(
        "[1b] slot discovery and parameter split",
        len(algo.slots) == EXPERT_SLOTS
        and algo.expert_numel == EXPERT_PARAMS
        and algo.shared_numel == SHARED_PARAMS,
        f"slots {len(algo.slots)} | expert {algo.expert_numel:,} | shared {algo.shared_numel:,}",
    )

    # ------------------------------------------------------------------ [2]
    # Same history on every client, then the same routing frequency on every
    # client: all residuals (hence all q) are equal, so weights are the sample
    # weights again and the aggregate matches FedAvg on every tensor.
    case2 = make_cfg(os.path.join(root, "case2"))
    algo2 = ExpertWoLFIMQFedAvg(case2, server.model)
    for cid in rho:
        for layer in LAYERS:
            algo2.ema[(cid, layer)] = np.full(NUM_EXPERTS, 1.0 / NUM_EXPERTS)

    uniform_f = {cid: {layer: [50, 50, 0, 0] for layer in LAYERS} for cid in rho}
    fed2 = run_fedavg(server, base_state, clients, rho)
    wolf2 = aggregate_wolf(server, algo2, clients, rho, uniform_f)
    d_shared2, d_expert2 = split_diff(fed2, wolf2)
    check(
        "[2] identical q for every client -> identical to FedAvg",
        max(d_shared2, d_expert2) < 1e-6,
        f"shared {d_shared2:.3e}, expert {d_expert2:.3e}",
    )
    # second round on the same instance, so the CSV must hold two rounds
    aggregate_wolf(server, algo2, clients, rho, uniform_f)

    # ------------------------------------------------------------------ [3]
    # Closed-form IMQ: |f - ema| = 0.25 with c = 0.1 -> q = 1 / (1 + 6.25).
    residual = np.array([0.25, 0.25, 0.25, 0.25])
    expected_q = 1.0 / (1.0 + (0.25 / case2.wolf_imq_c) ** 2)
    got_q = algo2._imq_q(residual)
    d3 = float(np.abs(got_q - expected_q).max())
    check(
        "[3] residual -> IMQ reliability closed form",
        d3 < 1e-12 and abs(expected_q - 1.0 / 7.25) < 1e-12,
        f"q={got_q[0]:.8f}, expected {expected_q:.8f}, max|Δ| {d3:.2e}",
    )
    check(
        "[3b] q is 1 at zero residual and strictly decreasing in residual",
        abs(float(algo2._imq_q(np.zeros(4))[0]) - 1.0) < 1e-12
        and float(algo2._imq_q(np.full(4, 0.05))[0]) > float(algo2._imq_q(np.full(4, 0.2))[0]),
        f"q(0)={algo2._imq_q(np.zeros(4))[0]:.4f} "
        f"q(.05)={algo2._imq_q(np.full(4, .05))[0]:.4f} "
        f"q(.2)={algo2._imq_q(np.full(4, .2))[0]:.4f}",
    )

    # ------------------------------------------------------------------ [4] / [5]
    # Clients whose histories predict different experts and whose current routing
    # disagrees: expert weights become non-trivial, while the shared tensors must
    # stay bit-identical to FedAvg.
    case4 = make_cfg(os.path.join(root, "case4"))
    algo4 = ExpertWoLFIMQFedAvg(case4, server.model)
    history = {0: [1.0, 0.0, 0.0, 0.0], 1: [1.0, 0.0, 0.0, 0.0], 2: [0.0, 0.0, 0.0, 1.0]}
    for cid in rho:
        for layer in LAYERS:
            algo4.ema[(cid, layer)] = np.array(history[cid], dtype=np.float64)

    skew = {
        0: {layer: [400, 0, 0, 0] for layer in LAYERS},
        1: {layer: [0, 400, 0, 0] for layer in LAYERS},
        2: {layer: [0, 0, 0, 400] for layer in LAYERS},
    }
    fed4 = run_fedavg(server, base_state, clients, rho)
    wolf4 = aggregate_wolf(server, algo4, clients, rho, skew)
    d_shared4, d_expert4 = split_diff(fed4, wolf4)
    check(
        "[4] shared tensors identical to FedAvg under extreme expert skew",
        d_shared4 < 1e-6,
        f"max|Δ| {d_shared4:.3e}",
    )
    check(
        "[4b] expert weights deviate from the sample weights",
        d_expert4 > 1e-5,
        f"max|Δ| {d_expert4:.3e}",
    )

    # Hand computation of blocks.1.ffn.experts.0.fc1.weight (expert 0).
    sample_alpha = {cid: float(rho[cid]) / sum(rho.values()) for cid in rho}
    q_by_cid = {}
    for cid in rho:
        current = np.array(skew[cid][1], dtype=np.float64)
        current = current / current.sum()
        old = np.array(history[cid], dtype=np.float64)
        q_by_cid[cid] = algo4._imq_q(np.abs(current - old))

    raw = {cid: sample_alpha[cid] * float(q_by_cid[cid][0]) for cid in rho}
    total_raw = sum(raw.values())
    hand_alpha = {cid: value / total_raw for cid, value in raw.items()}

    slot_name = "blocks.1.ffn.experts.0.fc1.weight"
    expected = torch.zeros_like(base_state[slot_name])
    for cid in rho:
        expected.add_(clients[cid][slot_name], alpha=hand_alpha[cid])
    d5 = float((expected - wolf4[slot_name]).abs().max())
    check(
        "[5] expert tensor equals the hand-computed WoLF-IMQ weighted mean",
        d5 < 1e-6,
        f"max|Δ| {d5:.3e} | q[e0] {[round(float(q_by_cid[c][0]), 5) for c in sorted(rho)]} | "
        f"alpha {[round(hand_alpha[c], 6) for c in sorted(rho)]}",
    )

    # ------------------------------------------------------------------ [6]
    # Only client 0 is selected: client 1's history must not move.
    case6 = make_cfg(os.path.join(root, "case6"))
    algo6 = ExpertWoLFIMQFedAvg(case6, server.model)
    reserved = np.array([0.1, 0.2, 0.3, 0.4])
    for layer in LAYERS:
        algo6.ema[(1, layer)] = reserved.copy()
    only0 = {0: {layer: [10, 20, 30, 40] for layer in LAYERS}}
    restore(server, base_state)
    aggregate_wolf(server, algo6, {0: clients[0]}, rho, only0, selected=[0])
    untouched = all(
        float(np.abs(algo6.ema[(1, layer)] - reserved).max()) == 0.0 for layer in LAYERS
    )
    check(
        "[6] unselected client history untouched",
        untouched and (0, 1) in algo6.ema and (0, 3) in algo6.ema and (0, 5) in algo6.ema,
        f"client1 kept {algo6.ema[(1, 1)].tolist()} | entries {len(algo6.ema)}",
    )

    # ------------------------------------------------------------------ [7]
    # The prediction must be the *old* EMA, and the EMA may only move after the
    # weights are built: q reflects |f - ema_old| and ema_new = beta*old+(1-beta)*f.
    case7 = make_cfg(os.path.join(root, "case7"))
    algo7 = ExpertWoLFIMQFedAvg(case7, server.model)
    old_ema = np.full(NUM_EXPERTS, 0.25)
    for layer in LAYERS:
        algo7.ema[(0, layer)] = old_ema.copy()
    rounding = {0: {layer: [50, 50, 0, 0] for layer in LAYERS}}
    restore(server, base_state)
    aggregate_wolf(server, algo7, {0: clients[0]}, rho, rounding, selected=[0])

    new_f = np.array([0.5, 0.5, 0.0, 0.0])
    expected_ema = 0.9 * old_ema + 0.1 * new_f
    d7a = float(np.abs(algo7.ema[(0, 1)] - expected_ema).max())
    d7b = float(np.abs(algo7.ema[(0, 5)] - expected_ema).max())
    check(
        "[7] EMA updated as beta*old + (1-beta)*f after aggregation",
        max(d7a, d7b) < 1e-12,
        f"max|Δ| block1 {d7a:.2e}, block5 {d7b:.2e}, got {algo7.ema[(0, 1)].round(6).tolist()}",
    )

    stats_path = os.path.join(case7.dir_res, "wolf_imq_stats.csv")
    rows = [r for r in read_csv(stats_path) if r["round"] == "1"]
    q_expected = 1.0 / (1.0 + (np.abs(new_f - old_ema) / case7.wolf_imq_c) ** 2)
    expert0_rows = {int(r["block"]): r for r in rows if int(r["expert"]) == 0}
    ok7 = True
    detail7 = []
    for layer in LAYERS:
        row = expert0_rows[layer]
        if abs(float(row["mean_q"]) - float(q_expected[0])) > 1e-6:
            ok7 = False
        detail7.append(f"b{layer} q={float(row['mean_q']):.4f}")
    check(
        "[7b] logged q uses the pre-update ema (not the post-update one)",
        ok7 and abs(q_expected[0] - 1.0 / 7.25) < 1e-9,
        f"expected {q_expected[0]:.6f} | " + " ".join(detail7),
    )

    # ------------------------------------------------------------------ [8]
    # No valid dispatch statistics anywhere: q = 1, no history written, no NaN.
    case8 = make_cfg(os.path.join(root, "case8"))
    algo8 = ExpertWoLFIMQFedAvg(case8, server.model)
    zeros = {cid: {layer: [0, 0, 0, 0] for layer in LAYERS} for cid in rho}
    fed8 = run_fedavg(server, base_state, clients, rho)
    wolf8 = aggregate_wolf(server, algo8, clients, rho, zeros)
    finite = all(torch.isfinite(v).all() for v in wolf8.values() if v.is_floating_point())
    d_shared8, d_expert8 = split_diff(fed8, wolf8)
    check(
        "[8] zero dispatch counts -> no NaN/Inf, no history, equals FedAvg",
        finite and max(d_shared8, d_expert8) < 1e-6 and len(algo8.ema) == 0,
        f"finite {finite}, shared {d_shared8:.3e}, expert {d_expert8:.3e}, ema {len(algo8.ema)}",
    )

    # ------------------------------------------------------------------ [9]
    check(
        "[9] expert / shared parameter totals",
        algo.expert_numel == EXPERT_PARAMS
        and algo.shared_numel == SHARED_PARAMS
        and len(algo.slots) == EXPERT_SLOTS,
        f"expert {algo.expert_numel:,} (expect {EXPERT_PARAMS:,}) | "
        f"shared {algo.shared_numel:,} (expect {SHARED_PARAMS:,}) | "
        f"slots {len(algo.slots)} (expect {EXPERT_SLOTS})",
    )

    # ------------------------------------------------------------------ [10]
    # wolf_imq_stats.csv layout: header + one row per (round, block, expert).
    stats2 = os.path.join(case2.dir_res, "wolf_imq_stats.csv")
    header = read_header(stats2)
    all_rows = read_csv(stats2)
    rounds_seen = sorted({r["round"] for r in all_rows}, key=int)
    per_round_ok = all(
        len([r for r in all_rows if r["round"] == rd]) == len(LAYERS) * NUM_EXPERTS
        for rd in rounds_seen
    )
    check(
        "[10] wolf_imq_stats.csv has header and 12 rows per round",
        header == STATS_COLUMNS
        and per_round_ok
        and len(all_rows) == 12 * len(rounds_seen)
        and rounds_seen == ["1", "2"],
        f"{len(all_rows)} rows over rounds {rounds_seen} | header ok {header == STATS_COLUMNS}",
    )
    check(
        "[10b] stats carry finite q / residual / tv and monotone min<=max",
        all(
            r["mean_q"]
            and r["min_q"]
            and r["max_q"]
            and float(r["min_q"]) <= float(r["max_q"])
            and (r["tv"] == "" or float(r["tv"]) >= 0.0)
            for r in all_rows
        ),
        f"sample row {all_rows[0]}",
    )

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
