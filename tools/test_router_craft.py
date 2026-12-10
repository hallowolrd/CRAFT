"""Acceptance checks for router_craft and router_expert_craft."""

import copy
import math
import sys

import torch
from omegaconf import OmegaConf

from fed.expert_craft import ExpertCRAFT
from fed.router_craft import RouterCRAFT, RouterExpertCRAFT
from fed.server import Server

FAILS = []
ROUTER_KEYS = ("blocks.1.ffn.router", "blocks.3.ffn.router", "blocks.5.ffn.router")


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def make_cfg(alg="fedavg", server_lr=0.1, shared_server_lr=1.0):
    base = OmegaConf.load("utils/config.yaml")
    over = OmegaConf.load("cfgs/cifar10_switch_vit_official.yaml")
    cfg = OmegaConf.merge(base, over)
    cfg.device = "cpu"
    cfg.dir_res = None
    cfg.alg = alg
    cfg.server_lr = server_lr
    cfg.shared_server_lr = shared_server_lr
    cfg.expert_rho_mode = "sample_count"
    cfg.num_classes = 10
    return cfg


def is_router(name):
    return any(name.startswith(key + ".") for key in ROUTER_KEYS)


def is_expert(name):
    return ".ffn.experts." in name


def build_clients(base_state, scales, seed=0):
    """Clients with per-client perturbation amplitude so CRAFT differs from FedAvg."""
    torch.manual_seed(seed)
    clients = {}
    for index, (cid, scale) in enumerate(scales.items()):
        torch.manual_seed(seed + 1 + index)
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


def set_rho(cfg, rho):
    """Mirror the real run: cfg.rho is indexed by client id."""
    array = [0.0] * (max(rho) + 1)
    for client_id, count in rho.items():
        array[int(client_id)] = float(count)
    cfg.rho = array


def run_fedavg(server, base_state, clients, rho, step=1.0):
    """Reference FedAvg at a given server step (the A-group baseline uses 1.0)."""
    restore(server, base_state)
    set_rho(server.cfg, rho)
    original = float(server.cfg.server_lr)
    server.cfg.server_lr = step
    try:
        server._aggregate_fedavg({"models": clients, "selected_clients": list(rho)})
        return {n: v.clone() for n, v in server.state.items()}
    finally:
        server.cfg.server_lr = original


def run_algo(server, base_state, clients, rho, factory, cfg=None):
    cfg = server.cfg if cfg is None else cfg
    restore(server, base_state)
    set_rho(cfg, rho)
    algo = factory(cfg, server.model)
    algo.aggregate(server, {"models": clients, "selected_clients": list(rho)})
    return {n: v.clone() for n, v in server.state.items()}, algo


def group_diff(a, b, predicate):
    """Max |Δ| over tensors accepted by ``predicate``."""
    worst = 0.0
    for name in a:
        if not a[name].is_floating_point() or not predicate(name):
            continue
        worst = max(worst, float((a[name] - b[name]).abs().max()))
    return worst


def finite(state):
    return all(torch.isfinite(v).all().item() for v in state.values() if v.is_floating_point())


def main():
    cfg = make_cfg()
    server = Server(cfg)
    base_state = {n: v.clone() for n, v in server.model.state_dict().items()}
    rho = {3: 120.0, 7: 60.0, 11: 20.0, 42: 300.0}
    clients = build_clients(base_state, {3: 0.02, 7: 0.30, 11: 0.05, 42: 0.90})

    # ---------------------------------------------------------------- grouping
    cfg_router = make_cfg(alg="router_craft")
    probe = RouterCRAFT(cfg_router, server.model)
    check(
        "[1] three router groups of 1,028 params",
        len(probe.router_group_ids) == 3 and probe.router_numel == 3084,
        f"groups={len(probe.router_group_ids)} numel={probe.router_numel}",
    )
    check(
        "[1b] expert groups untouched",
        len(probe.expert_group_ids) == 24,
        f"expert_groups={len(probe.expert_group_ids)}",
    )
    check(
        "[1c] router names leave the FedAvg set",
        not any(name in probe.craft_names and not is_router(name) for name in probe.craft_names)
        and all(
            any(name.startswith(key + ".") for key in ROUTER_KEYS)
            for name in probe.craft_names
        ),
        f"craft_names={len(probe.craft_names)}",
    )
    total = sum(v.numel() for v in base_state.values())
    expert_numel = sum(
        v.numel() for n, v in base_state.items() if is_expert(n) and n.endswith((".weight", ".bias"))
    )
    router_numel = sum(v.numel() for n, v in base_state.items() if is_router(n))
    check(
        "[2] parameter budgets",
        total == 9504278 and expert_numel == 6306816 and router_numel == 3084,
        f"total={total:,} expert={expert_numel:,} router={router_numel:,}",
    )
    check(
        "[2b] router_craft craft side = router only",
        probe.craft_numel == 3084,
        f"craft_numel={probe.craft_numel}",
    )

    cfg_re = make_cfg(alg="router_expert_craft")
    probe_re = RouterExpertCRAFT(cfg_re, server.model)
    check(
        "[2c] router_expert_craft craft side = router + expert",
        probe_re.craft_numel == 3084 + 6306816,
        f"craft_numel={probe_re.craft_numel:,}",
    )

    # ------------------------------------------------------------ router_craft
    fedavg_state = run_fedavg(server, base_state, clients, rho)
    rc_state, rc_algo = run_algo(
        server, base_state, clients, rho, lambda c, m: RouterCRAFT(c, m)
    )
    check(
        "[3] router_craft: expert tensors equal sample-weighted FedAvg",
        group_diff(rc_state, fedavg_state, is_expert) < 1e-6,
        f"maxdiff={group_diff(rc_state, fedavg_state, is_expert):.3e}",
    )
    check(
        "[4] router_craft: router tensors differ from FedAvg",
        group_diff(rc_state, fedavg_state, is_router) > 1e-4,
        f"maxdiff={group_diff(rc_state, fedavg_state, is_router):.3e}",
    )
    check(
        "[5] router_craft: attention/norm/head equal FedAvg",
        group_diff(rc_state, fedavg_state, lambda n: not is_router(n) and not is_expert(n)) < 1e-6,
        f"maxdiff={group_diff(rc_state, fedavg_state, lambda n: not is_router(n) and not is_expert(n)):.3e}",
    )
    check("[6] router_craft: outputs finite", finite(rc_state))

    # router update must be the CRAFT solve scaled by the router step
    step = 0.1
    manual_worst = 0.0
    for key in ROUTER_KEYS:
        names = [f"{key}.weight", f"{key}.bias"]
        expected_dir = rc_algo.previous_craft_updates[key]
        actual_update = torch.cat(
            [((base_state[n] - rc_state[n]) / step).reshape(-1) for n in names]
        )
        manual_worst = max(manual_worst, float((expected_dir - actual_update).abs().max()))
    check(
        "[7] router_craft: written update = router_step * CRAFT solve",
        manual_worst < 1e-5,
        f"maxdiff={manual_worst:.3e}",
    )

    # ------------------------------------------------------ router_expert_craft
    re_state, _ = run_algo(
        server, base_state, clients, rho, lambda c, m: RouterExpertCRAFT(c, m)
    )
    check(
        "[8] router_expert_craft: expert tensors differ from FedAvg",
        group_diff(re_state, fedavg_state, is_expert) > 1e-4,
        f"maxdiff={group_diff(re_state, fedavg_state, is_expert):.3e}",
    )
    check(
        "[9] router_expert_craft: shared tensors equal FedAvg",
        group_diff(re_state, fedavg_state, lambda n: not is_router(n) and not is_expert(n)) < 1e-6,
        f"maxdiff={group_diff(re_state, fedavg_state, lambda n: not is_router(n) and not is_expert(n)):.3e}",
    )
    check("[10] router_expert_craft: outputs finite", finite(re_state))

    ec_state, _ = run_algo(server, base_state, clients, rho, lambda c, m: ExpertCRAFT(c, m))
    check(
        "[11] router_expert_craft equals expert_craft outside the router",
        group_diff(re_state, ec_state, lambda n: not is_router(n)) < 1e-6
        and group_diff(re_state, ec_state, is_router) > 1e-4,
        f"non-router diff={group_diff(re_state, ec_state, lambda n: not is_router(n)):.3e} "
        f"router diff={group_diff(re_state, ec_state, is_router):.3e}",
    )

    # --------------------------------------------------------------- edge cases
    single_rho = {5: 10.0}
    single_clients = build_clients(base_state, {5: 0.40})
    s_state, _ = run_algo(
        server, base_state, single_clients, single_rho, lambda c, m: RouterCRAFT(c, m)
    )
    worst = 0.0
    for key in ROUTER_KEYS:
        for suffix in ("weight", "bias"):
            name = f"{key}.{suffix}"
            expected = base_state[name] - step * (base_state[name] - single_clients[5][name])
            worst = max(worst, float((s_state[name] - expected).abs().max()))
    check(
        "[12] single client: CRAFT degenerates to that client's delta",
        worst < 1e-6,
        f"maxdiff={worst:.3e}",
    )

    half_cfg = make_cfg(alg="router_craft", shared_server_lr=0.5)
    half_state, _ = run_algo(
        server,
        base_state,
        clients,
        rho,
        lambda c, m: RouterCRAFT(c, m),
        cfg=half_cfg,
    )
    worst = 0.0
    for name in base_state:
        if not base_state[name].is_floating_point() or is_router(name):
            continue
        expected = base_state[name] + 0.5 * (fedavg_state[name] - base_state[name])
        worst = max(worst, float((half_state[name] - expected).abs().max()))
    check(
        "[13] shared_server_lr scales the FedAvg side",
        worst < 1e-6,
        f"maxdiff={worst:.3e}",
    )

    override_cfg = make_cfg(alg="router_craft")
    override_cfg.router_server_lr = 0.4
    ov_state, ov_algo = run_algo(
        server,
        base_state,
        clients,
        rho,
        lambda c, m: RouterCRAFT(c, m),
        cfg=override_cfg,
    )
    check(
        "[14] router_server_lr override is honoured",
        abs(ov_algo.router_step_size - 0.4) < 1e-9
        and group_diff(ov_state, rc_state, is_router) > 1e-4,
        f"router_step={ov_algo.router_step_size:g} "
        f"router diff vs 0.1={group_diff(ov_state, rc_state, is_router):.3e}",
    )

    # history across rounds
    restore(server, base_state)
    set_rho(server.cfg, rho)
    algo = RouterCRAFT(server.cfg, server.model)
    res = {"models": clients, "selected_clients": list(rho)}
    algo.aggregate(server, res)
    first_history = {k: v.clone() for k, v in algo.previous_craft_updates.items()}
    check(
        "[15] history kept per CRAFT group",
        sorted(first_history) == sorted(ROUTER_KEYS),
        f"keys={sorted(first_history)}",
    )
    state_after_one = {n: v.clone() for n, v in server.state.items()}
    algo.aggregate(server, res)
    check(
        "[16] second round uses the previous direction",
        any(
            float((first_history[k] - algo.previous_craft_updates[k]).abs().max()) > 1e-7
            for k in ROUTER_KEYS
        ),
        "history changed between rounds",
    )
    check(
        "[16b] second round output finite",
        finite(server.state),
    )

    cfg_bad = make_cfg(alg="router_craft")
    if "router_server_lr" in cfg_bad:
        del cfg_bad["router_server_lr"]
    set_rho(cfg_bad, rho)
    fallback = RouterCRAFT(cfg_bad, server.model)
    check(
        "[17] without override the router step follows --server_lr",
        abs(fallback.router_step_size - float(cfg_bad.server_lr)) < 1e-9,
        f"router_step={fallback.router_step_size:g} server_lr={float(cfg_bad.server_lr):g}",
    )

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
