"""Measure how large a step CRAFT takes on the shared half vs FedAvg.

If CRAFT's shared update norm is much larger than the sample-weighted mean
update, the accuracy gain could simply be a larger effective learning rate
rather than a better aggregation direction.
"""

import torch
from omegaconf import OmegaConf

from fed.server import Server


def make_cfg(alg, server_lr, shared_lr=None):
    base = OmegaConf.load("utils/config.yaml")
    over = OmegaConf.load("cfgs/cifar10_switch_vit_official.yaml")
    cfg = OmegaConf.merge(base, over)
    cfg.device = "cpu"
    cfg.dir_res = None
    cfg.alg = alg
    cfg.server_lr = server_lr
    cfg.num_classes = 10
    if shared_lr is not None:
        cfg.shared_server_lr = shared_lr
    return cfg


def main():
    rho = {i: float(20 + 15 * i) for i in range(8)}
    cfg0 = make_cfg("shared_craft", 0.1)
    cfg0.rho = dict(rho)
    srv0 = Server(cfg0)
    base = {n: v.clone() for n, v in srv0.state.items()}
    expert_names = srv0.algorithm.expert_names

    torch.manual_seed(3)
    clients = {}
    for cid in rho:
        st = {}
        for n, v in base.items():
            st[n] = v + torch.randn_like(v) * 0.02 if v.is_floating_point() else v.clone()
        clients[cid] = st

    def run(alg, srv_lr, shared_lr=None):
        cfg = make_cfg(alg, srv_lr, shared_lr)
        cfg.rho = dict(rho)
        s = Server(cfg)
        s.model.load_state_dict({n: v.clone() for n, v in base.items()})
        s.state = s.model.state_dict()
        s.aggregate({"models": clients, "selected_clients": list(rho)})
        return {n: v.clone() for n, v in s.state.items()}

    sc = run("shared_craft", 0.1)
    fa = run("fedavg", 1.0)
    cr = run("craft", 0.1)

    def norm_diff(state, names_filter):
        total = 0.0
        for n in base:
            if not base[n].is_floating_point():
                continue
            if not names_filter(n):
                continue
            total += float((state[n] - base[n]).pow(2).sum())
        return total ** 0.5

    is_shared = lambda n: n not in expert_names
    is_expert = lambda n: n in expert_names

    sc_sh = norm_diff(sc, is_shared)
    fa_sh = norm_diff(fa, is_shared)
    cr_sh = norm_diff(cr, is_shared)
    sc_ex = norm_diff(sc, is_expert)
    fa_ex = norm_diff(fa, is_expert)

    print("=== shared half: update L2 norm after one round ===")
    print(f"  shared_craft (CRAFT 0.1)      {sc_sh:.6e}")
    print(f"  full craft   (CRAFT 0.1)      {cr_sh:.6e}")
    print(f"  fedavg       (FedAvg 1.0)     {fa_sh:.6e}")
    print(f"  ratio CRAFT/FedAvg            {sc_sh / fa_sh:.3f}x")
    print()
    print("=== expert half ===")
    print(f"  shared_craft (FedAvg 1.0)     {sc_ex:.6e}")
    print(f"  fedavg       (FedAvg 1.0)     {fa_ex:.6e}")
    print(f"  ratio                         {sc_ex / fa_ex:.3f}x")
    print()
    print("=== per-tensor shared detail (first 12) ===")
    shown = 0
    for n in base:
        if not base[n].is_floating_point() or not is_shared(n):
            continue
        a = float((sc[n] - base[n]).norm())
        b = float((fa[n] - base[n]).norm())
        r = a / b if b > 0 else float("inf")
        print(f"  {n:<42s} craft={a:.4e}  fedavg={b:.4e}  {r:6.2f}x")
        shown += 1
        if shown >= 12:
            break


if __name__ == "__main__":
    main()
