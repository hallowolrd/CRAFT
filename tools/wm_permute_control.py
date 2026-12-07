"""Control experiment: inject real permutation misalignment into the client uploads.

The FedAvg protocol gives every client the *same* starting weights, so the expert
slots never drift apart and the matching step has nothing to fix.  This control
checks that the implementation is nevertheless able to fix misalignment when it
exists, on real data:

1. take the recorded round ``t`` snapshot (global ``theta_t`` + uploads);
2. renumber every client's experts and expert-internal hidden units with an
   **independent random permutation** (function preserving, so each client is
   still a valid model - it only sits in the wrong slots);
3. aggregate those uploads twice, with plain FedAvg and with WM+FedAvg, and also
   aggregate the untouched uploads (the reference point);
4. report global test accuracy / loss for all three aggregated models.

Expected outcome if the implementation is correct: the injected misalignment
hurts plain FedAvg, and WM+FedAvg lands back on the reference aggregation
(bit-identical state, therefore identical metrics).

Usage::

    python tools/wm_permute_control.py --dump <round_1.pt> --out <json>
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.dataset import init_dataset  # noqa: E402
from fed.federate import cal_client_test_accu, cal_loss  # noqa: E402
from fed.fedavg_wm import FedAvgWM  # noqa: E402
from fed.moe_nets import build_vit_moe  # noqa: E402
from fed.nets import get_loss_func  # noqa: E402
from fed.server import Server  # noqa: E402
from fed.wm import (align_client_state, expert_keys, moe_prefixes,  # noqa: E402
                    num_experts)
from tools.wm_selftest import permute_state  # noqa: E402


def build_model(cfg, device):
    model = build_vit_moe(cfg)
    model.loss = get_loss_func(cfg)
    return model.to(device)


def evaluate_state(model, dataset, cfg):
    model.eval()
    loss = float(cal_loss(cfg, model, dataset))
    accus = cal_client_test_accu(cfg, model, dataset)
    return loss, float(np.mean(accus))


def fake_server(dump, model, mode):
    cfg = SimpleNamespace(rho=dump["rho"], server_lr=dump["server_lr"], wm_mode=mode, alg="wmed")
    device = next(model.parameters()).device
    state = {k: v.detach().clone().to(device) for k, v in dump["global"].items()}
    return SimpleNamespace(cfg=cfg, state=state, model=model)


def aggregate(dump, uploads, model_t, mode, device):
    srv = fake_server(dump, copy.deepcopy(model_t), mode)
    res_clients = {"selected_clients": list(dump["selected"]), "models": uploads}
    if mode == "fedavg":
        Server._aggregate_fedavg(srv, res_clients)
        return srv.state, None
    wm = FedAvgWM(srv.cfg, srv.model)
    wm.aggregate(srv, res_clients)
    return srv.state, wm.last_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--perm-seed", type=int, default=7)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        args.device = "cpu"

    dir_res = os.path.dirname(os.path.dirname(os.path.abspath(args.dump)))
    cfg_path = os.path.join(dir_res, "config.yaml")
    cfg = OmegaConf.load(cfg_path)
    cfg.device = args.device

    dump = torch.load(args.dump, map_location="cpu", weights_only=False)
    cfg.rho = dump["rho"]
    dataset = init_dataset(cfg)
    print(f"[control] round {dump['round']}, {len(dump['selected'])} clients, "
          f"device={args.device}", flush=True)

    model_t = build_model(cfg, args.device)
    prefixes = moe_prefixes(dump["global"])
    n_experts = num_experts(dump["global"], prefixes[0])

    # independent random renumbering per client (function preserving)
    rng = np.random.default_rng(args.perm_seed)
    permuted = {}
    for cid in dump["selected"]:
        state = {k: v for k, v in dump["clients"][cid].items()}
        expert_perms = {p: rng.permutation(n_experts) for p in prefixes}
        hidden_perms = {
            p: [rng.permutation(dump["global"][expert_keys(p, e)[0]].shape[0])
                for e in range(n_experts)]
            for p in prefixes
        }
        permuted[cid] = {k: v.to(args.device) for k, v in
                         permute_state(state, prefixes, expert_perms, hidden_perms).items()}

    uploads_clean = {
        cid: {k: v.to(args.device) for k, v in dump["clients"][cid].items()}
        for cid in dump["selected"]
    }

    def with_state(state):
        model = copy.deepcopy(model_t)
        model.load_state_dict({k: v.to(args.device) for k, v in state.items()})
        return model

    out = {"dump": args.dump, "round": int(dump["round"]), "perm_seed": args.perm_seed}

    ref_state, _ = aggregate(dump, uploads_clean, model_t, "fedavg", args.device)
    out["reference_fedavg"] = dict(zip(("test_loss", "test_acc"),
                                       evaluate_state(with_state(ref_state), dataset, cfg)))

    out["permuted_fedavg"] = {}
    out["permuted_fedavg_state"] = None
    pa_state, _ = aggregate(dump, permuted, model_t, "fedavg", args.device)
    out["permuted_fedavg"] = dict(zip(("test_loss", "test_acc"),
                                      evaluate_state(with_state(pa_state), dataset, cfg)))

    pw_state, stats = aggregate(dump, permuted, model_t, "match", args.device)
    out["permuted_wmed"] = dict(zip(("test_loss", "test_acc"),
                                    evaluate_state(with_state(pw_state), dataset, cfg)))
    n_exp = max(stats["expert_perm_total"], 1)
    n_h = max(stats["hidden_unit_total"], 1)
    out["permuted_wmed_stats"] = {
        "expert_perm_nonid_pct": 100.0 * stats["expert_perm_nonidentity"] / n_exp,
        "hidden_unit_moved_pct": 100.0 * stats["hidden_unit_moved"] / n_h,
        "hungarian_solves": int(stats["hungarian_solves"]),
    }

    out["max_abs_state_diff_wmed_vs_reference"] = max(
        float((ref_state[k] - pw_state[k]).abs().max()) for k in ref_state
    )
    out["max_abs_state_diff_fedavg_vs_reference"] = max(
        float((ref_state[k] - pa_state[k]).abs().max()) for k in ref_state
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"reference  : acc {out['reference_fedavg']['test_acc']:.4f} "
          f"loss {out['reference_fedavg']['test_loss']:.4f}")
    print(f"permuted   FedAvg   : acc {out['permuted_fedavg']['test_acc']:.4f} "
          f"loss {out['permuted_fedavg']['test_loss']:.4f}")
    print(f"permuted   WM+FedAvg: acc {out['permuted_wmed']['test_acc']:.4f} "
          f"loss {out['permuted_wmed']['test_loss']:.4f}")
    print(f"wmed found non-identity expert perms in "
          f"{out['permuted_wmed_stats']['expert_perm_nonid_pct']:.1f}% of client-blocks, "
          f"moved {out['permuted_wmed_stats']['hidden_unit_moved_pct']:.2f}% of hidden units")
    print(f"max |state(wmed) - state(reference)| = "
          f"{out['max_abs_state_diff_wmed_vs_reference']:.3e}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
