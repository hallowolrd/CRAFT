"""Acceptance checks for shared_craft (CRAFT on shared params, FedAvg on experts)."""

import copy
import sys

import torch
from omegaconf import OmegaConf

from fed.craft import CRAFT
from fed.expert_craft import EXPERT_PARAM_PATTERN
from fed.server import Server
from fed.shared_craft import SharedCRAFT

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def make_cfg(alg, server_lr):
    base = OmegaConf.load("utils/config.yaml")
    over = OmegaConf.load("cfgs/cifar10_switch_vit_official.yaml")
    cfg = OmegaConf.merge(base, over)
    cfg.device = "cpu"
    cfg.dir_res = None
    cfg.alg = alg
    cfg.server_lr = server_lr
    cfg.num_classes = 10
    return cfg


def build_clients(base_state, rho, seed=0, scale=0.05):
    torch.manual_seed(seed)
    clients = {}
    for cid in rho:
        state = {}
        for name, value in base_state.items():
            if value.is_floating_point():
                state[name] = value + torch.randn_like(value) * scale
            else:
                state[name] = value.clone()
        clients[cid] = state
    return clients


def restore(server, base_state):
    server.model.load_state_dict({n: v.clone() for n, v in base_state.items()})
    server.state = server.model.state_dict()


def split_state(state, expert_names):
    expert = {n: v.clone() for n, v in state.items() if n in expert_names}
    shared = {n: v.clone() for n, v in state.items() if n not in expert_names}
    return expert, shared


def max_diff(a, b):
    return max(float((a[n] - b[n]).abs().max()) for n in a)


def run_once(alg, server_lr, base_state, clients, rho):
    cfg = make_cfg(alg, server_lr)
    cfg.rho = dict(rho)
    server = Server(cfg)
    restore(server, base_state)
    res = {"models": clients, "selected_clients": list(rho)}
    server.aggregate(res)
    return server, {n: v.clone() for n, v in server.state.items()}


def manual_fedavg_experts(base_state, clients, rho, expert_names, step=1.0):
    selected = list(rho)
    weights = [float(rho[c]) for c in selected]
    total = sum(weights)
    out = {}
    for name, current in base_state.items():
        if not current.is_floating_point() or name not in expert_names:
            continue
        update = torch.zeros_like(current)
        for cid, w in zip(selected, weights, strict=True):
            update.add_(clients[cid][name] - current, alpha=w / total)
        out[name] = current + step * update
    return out


def main():
    cfg0 = make_cfg("shared_craft", 0.1)
    server0 = Server(cfg0)
    base_state = {n: v.clone() for n, v in server0.state.items()}
    alg = server0.algorithm
    expert_names = alg.expert_names

    # [1] grouping
    expert_numel = sum(alg.groups[i]["numel"] for i in alg.expert_group_ids)
    shared_numel = sum(alg.groups[i]["numel"] for i in alg.shared_group_ids)
    check(
        "[1] group split",
        len(alg.shared_group_ids) == 44
        and len(alg.expert_group_ids) == 24
        and expert_numel == 6306816
        and shared_numel == 3197462,
        f"shared={len(alg.shared_group_ids)}/{shared_numel:,} "
        f"expert={len(alg.expert_group_ids)}/{expert_numel:,}",
    )

    # router must sit inside the CRAFT (shared) set
    router_ids = [i for i, g in enumerate(alg.groups) if g["key"].endswith(".ffn.router")]
    check(
        "[1b] router under CRAFT",
        bool(router_ids) and all(i in alg.shared_group_ids for i in router_ids),
        f"router groups={[alg.groups[i]['key'] for i in router_ids]}",
    )

    rho = {0: 100.0, 1: 200.0, 2: 400.0}
    clients = build_clients(base_state, rho, seed=0)

    _, fed = run_once("fedavg", 1.0, base_state, clients, rho)
    _, craft = run_once("craft", 0.1, base_state, clients, rho)
    _, sc = run_once("shared_craft", 0.1, base_state, clients, rho)

    sc_exp, sc_sh = split_state(sc, expert_names)
    fed_exp, _ = split_state(fed, expert_names)
    _, craft_sh = split_state(craft, expert_names)

    # [2] expert half equals plain FedAvg at step 1.0
    d2 = max_diff(sc_exp, fed_exp)
    check("[2] expert half == FedAvg(1.0)", d2 == 0.0, f"max|diff|={d2:.3e}")

    # [3] shared half equals full-model CRAFT at step 0.1
    d3 = max_diff(sc_sh, craft_sh)
    check("[3] shared half == CRAFT(0.1)", d3 == 0.0, f"max|diff|={d3:.3e}")

    # [4] manual FedAvg on experts
    manual = manual_fedavg_experts(base_state, clients, rho, expert_names, step=1.0)
    d4 = max_diff(sc_exp, manual)
    check("[4] expert half == hand-computed FedAvg", d4 < 1e-6, f"max|diff|={d4:.3e}")

    # [5] share/expert halves are decoupled: changing expert uploads only must
    # leave the CRAFT-aggregated shared half untouched.
    shared_only_shift = {}
    for name, value in base_state.items():
        if value.is_floating_point() and name not in expert_names:
            shared_only_shift[name] = value + torch.randn_like(value) * 0.05
        elif value.is_floating_point():
            shared_only_shift[name] = value.clone()
        else:
            shared_only_shift[name] = value.clone()
    expert_shift = {}
    for name, value in base_state.items():
        if value.is_floating_point() and name in expert_names:
            expert_shift[name] = value + torch.randn_like(value) * 0.5
        else:
            expert_shift[name] = shared_only_shift[name]
    cl_a = {cid: shared_only_shift for cid in rho}
    cl_b = {cid: expert_shift for cid in rho}

    cfgX = make_cfg("shared_craft", 0.1)
    cfgX.rho = dict(rho)
    srvX = Server(cfgX)
    restore(srvX, base_state)
    srvX.aggregate({"models": cl_a, "selected_clients": list(rho)})
    sh_a = split_state(dict(srvX.state), expert_names)[1]

    cfgY = make_cfg("shared_craft", 0.1)
    cfgY.rho = dict(rho)
    srvY = Server(cfgY)
    restore(srvY, base_state)
    srvY.aggregate({"models": cl_b, "selected_clients": list(rho)})
    sh_b = split_state(dict(srvY.state), expert_names)[1]

    d5 = max_diff(sh_a, sh_b)
    check("[5] shared half decoupled from expert uploads", d5 == 0.0, f"max|diff|={d5:.3e}")

    # [5b] single usable client -> solver returns that client's update verbatim
    zero_clients = {cid: dict(base_state) for cid in rho}
    one_shifted = dict(base_state)
    torch.manual_seed(11)
    for name, value in base_state.items():
        if value.is_floating_point() and name not in expert_names:
            one_shifted[name] = value + torch.randn_like(value) * 0.1
    zero_clients[rho and list(rho)[0]] = one_shifted
    cfgZ = make_cfg("shared_craft", 0.1)
    cfgZ.rho = dict(rho)
    srvZ = Server(cfgZ)
    restore(srvZ, base_state)
    srvZ.aggregate({"models": zero_clients, "selected_clients": list(rho)})
    first_id = list(rho)[0]
    hand_one = {
        n: base_state[n] - 0.1 * (base_state[n] - one_shifted[n])
        for n in base_state
        if n not in expert_names and base_state[n].is_floating_point()
    }
    got_one = split_state(dict(srvZ.state), expert_names)[1]
    got_one = {n: got_one[n] for n in hand_one}
    d5b = max_diff(got_one, hand_one)
    check("[5b] single usable client returns its own update", d5b < 1e-6, f"max|diff|={d5b:.3e}")

    # [6] multi-round: expert half keeps matching the hand-computed FedAvg
    cfgA = make_cfg("shared_craft", 0.1)
    cfgA.rho = dict(rho)
    srv_sc = Server(cfgA)
    restore(srv_sc, base_state)

    all_ok = True
    detail = []
    for rnd in range(3):
        cur = {n: v.clone() for n, v in srv_sc.state.items()}
        cl = build_clients(cur, rho, seed=rnd + 1)
        srv_sc.aggregate({"models": cl, "selected_clients": list(rho)})
        got_exp = split_state(dict(srv_sc.state), expert_names)[0]
        want_exp = manual_fedavg_experts(cur, cl, rho, expert_names, step=1.0)
        d = max_diff(got_exp, want_exp)
        finite = all(torch.isfinite(v).all() for v in srv_sc.state.values())
        detail.append(f"r{rnd + 1}:{d:.1e}")
        all_ok = all_ok and d < 1e-6 and finite
    check("[6] multi-round expert half stays exact", all_ok, " ".join(detail))

    # [7] step scaling is linear on the expert half
    cfgD = make_cfg("shared_craft", 0.1)
    cfgD.shared_server_lr = 0.5
    cfgD.rho = dict(rho)
    srvD = Server(cfgD)
    restore(srvD, base_state)
    srvD.aggregate({"models": clients, "selected_clients": list(rho)})
    half = 0.5
    hand = manual_fedavg_experts(base_state, clients, rho, expert_names, step=half)
    d7 = max_diff(split_state(dict(srvD.state), expert_names)[0], hand)
    check("[7] expert step scaling", d7 < 1e-6, f"max|diff|={d7:.3e}")

    print()
    if FAILS:
        print("FAILED:", FAILS)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
