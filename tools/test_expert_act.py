"""Acceptance checks for expert_act_fedavg (expert groups weighted by token dispatch)."""

import copy
import sys

import torch
from omegaconf import OmegaConf

from fed.expert_act_fedavg import EXPERT_PARAM_PATTERN, ExpertActFedAvg
from fed.server import Server

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def make_cfg():
    base = OmegaConf.load("utils/config.yaml")
    over = OmegaConf.load("cfgs/cifar10_switch_vit_official.yaml")
    cfg = OmegaConf.merge(base, over)
    cfg.device = "cpu"
    cfg.dir_res = None
    cfg.alg = "fedavg"
    cfg.server_lr = 1.0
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


def run_fedavg(server, base_state, clients, rho):
    restore(server, base_state)
    server.cfg.rho = dict(rho)
    res = {"models": clients, "selected_clients": list(rho)}
    server._aggregate_fedavg(res)
    return {n: v.clone() for n, v in server.state.items()}


def run_activation(server, base_state, clients, rho, counts):
    restore(server, base_state)
    server.cfg.rho = dict(rho)
    algo = ExpertActFedAvg(server.cfg, server.model)
    res = {
        "models": clients,
        "selected_clients": list(rho),
        "expert_token_counts": counts,
    }
    algo.aggregate(server, res)
    return {n: v.clone() for n, v in server.state.items()}, algo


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


def main():
    cfg = make_cfg()
    server = Server(cfg)
    base_state = {n: v.clone() for n, v in server.state.items()}

    rho = {0: 100, 1: 200, 2: 400}
    clients = build_clients(base_state, rho)
    layers = [1, 3, 5]
    num_experts = 4

    # ------------------------------------------------------------------ [1]
    # Counts proportional to sample count -> both weightings coincide, so the
    # result must match plain sample-weighted FedAvg on every tensor.
    prop_counts = {
        cid: {layer: [n * (layer + 1)] * num_experts for layer in layers}
        for cid, n in rho.items()
    }
    fed = run_fedavg(server, base_state, clients, rho)
    act, algo = run_activation(server, base_state, clients, rho, prop_counts)
    d_shared, d_expert = split_diff(fed, act)
    check(
        "[1] counts ∝ sample count -> identical to FedAvg (both halves)",
        max(d_shared, d_expert) < 1e-6,
        f"shared {d_shared:.3e}, expert {d_expert:.3e}",
    )
    check(
        "[1b] slot discovery",
        len(algo.slots) == len(layers) * num_experts,
        f"{len(algo.slots)} slots | expert params {algo.expert_numel:,} | "
        f"shared {algo.shared_numel:,}",
    )

    # ------------------------------------------------------------------ [2]
    # Hand example: equal sample counts, dispatch counts [100, 300, 600].
    rho3 = {0: 100, 1: 100, 2: 100}
    clients3 = build_clients(base_state, rho3)
    algo_probe = ExpertActFedAvg(cfg, server.model)
    sample_alphas = {cid: 1.0 / 3 for cid in rho3}

    hand_counts = {
        cid: {1: [v, 0, 0, 0], 3: [1, 1, 1, 1], 5: [1, 1, 1, 1]}
        for cid, v in {0: 100, 1: 300, 2: 600}.items()
    }
    act_alphas, fallback1 = algo_probe._activation_alphas([0, 1, 2], hand_counts, sample_alphas)
    got = [act_alphas[(1, 0)][cid] for cid in (0, 1, 2)]
    check(
        "[2] hand example [100,300,600] -> [0.1,0.3,0.6]",
        max(abs(g - e) for g, e in zip(got, [0.1, 0.3, 0.6])) < 1e-12,
        f"got {[round(g, 4) for g in got]} | fallback {fallback1}",
    )

    # ------------------------------------------------------------------ [3]
    # block 1 / expert 3 gets zero tokens from every client -> sample fallback.
    zero_counts = {
        cid: {1: [v, 50, 50, 0], 3: [10, 10, 10, 10], 5: [10, 10, 10, 10]}
        for cid, v in {0: 100, 1: 300, 2: 600}.items()
    }
    act_alphas2, fallback2 = algo_probe._activation_alphas([0, 1, 2], zero_counts, sample_alphas)
    check("[3] all-zero expert group detected", fallback2 == [(1, 3)], f"fallback {fallback2}")
    check(
        "[3b] zero group uses sample weights",
        all(abs(act_alphas2[(1, 3)][c] - sample_alphas[c]) < 1e-12 for c in rho3),
        f"{[round(act_alphas2[(1, 3)][c], 4) for c in rho3]}",
    )

    # ------------------------------------------------------------------ [4]
    # Shared tensors must stay identical to FedAvg even when expert weights are
    # maximally skewed (each client sends everything to a different expert).
    skewed = {
        0: {layer: [900, 0, 0, 0] for layer in layers},
        1: {layer: [0, 0, 900, 0] for layer in layers},
        2: {layer: [0, 900, 0, 0] for layer in layers},
    }
    act4, _ = run_activation(server, base_state, clients3, rho3, skewed)
    fed3 = run_fedavg(server, base_state, clients3, rho3)
    d_shared4, d_expert4 = split_diff(fed3, act4)
    check("[4] shared tensors identical to FedAvg", d_shared4 < 1e-6, f"max|Δ| {d_shared4:.3e}")
    check(
        "[4b] skewed expert weights do change expert tensors",
        d_expert4 > 1e-4,
        f"max|Δ| {d_expert4:.3e}",
    )

    # ------------------------------------------------------------------ [5]
    # Direct arithmetic: one expert tensor must equal the activation-weighted
    # mean of the client uploads (server_lr = 1).
    slot_name = "blocks.1.ffn.experts.0.fc1.weight"
    expected = torch.zeros_like(base_state[slot_name])
    for cid, weight in zip((0, 1, 2), (0.1, 0.3, 0.6)):
        expected.add_(clients3[cid][slot_name], alpha=weight)
    act5, _ = run_activation(server, base_state, clients3, rho3, hand_counts)
    d5 = float((expected - act5[slot_name]).abs().max())
    check("[5] activation-weighted mean on one expert tensor", d5 < 1e-6, f"max|Δ| {d5:.3e}")

    # ------------------------------------------------------------------ [6]
    # server_lr must scale the expert step linearly.
    c_half = copy.deepcopy(cfg)
    c_half.server_lr = 0.5
    server.cfg.server_lr = 0.5
    act6, _ = run_activation(server, base_state, clients3, rho3, hand_counts)
    server.cfg.server_lr = 1.0
    expect_half = base_state[slot_name] + 0.5 * (act5[slot_name] - base_state[slot_name])
    d6 = float((expect_half - act6[slot_name]).abs().max())
    check("[6] server_lr scales the expert step", d6 < 1e-6, f"max|Δ| {d6:.3e}")

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
