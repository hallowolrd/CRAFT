"""Repeat-evaluation noise probe.

``wm_same_round`` reported ``max_abs_state_diff == 0.0`` between the FedAvg and
the WM+FedAvg aggregate, yet the reported test *loss* differed by ~2e-3.  Such a
difference cannot come from aggregation, so it must be evaluation noise.  This
evaluates one fixed state several times and measures the spread, which sets the
floor below which a loss difference is meaningless.

Usage::

    python tools/eval_noise.py --dump <dir_res>/dumps/round_250.pt --out <json>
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
from fed.moe_nets import build_vit_moe  # noqa: E402
from fed.nets import get_loss_func  # noqa: E402
from fed.server import Server  # noqa: E402


def build_model(cfg, device):
    model = build_vit_moe(cfg)
    model.loss = get_loss_func(cfg)
    return model.to(device)


def evaluate_state(model, dataset, cfg):
    model.eval()
    loss = float(cal_loss(cfg, model, dataset))
    accus = cal_client_test_accu(cfg, model, dataset)
    return loss, float(np.mean(accus)), float(np.std(accus))


def load_cfg_from_dump(dump_path):
    dir_res = os.path.dirname(os.path.dirname(os.path.abspath(dump_path)))
    return OmegaConf.load(os.path.join(dir_res, "config.yaml")), dir_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    dev = torch.device(args.device)
    cfg, dir_res = load_cfg_from_dump(args.dump)
    dataset = init_dataset(cfg)
    dump = torch.load(args.dump, map_location="cpu", weights_only=False)

    model_t = build_model(cfg, dev)
    # rebuild plain FedAvg from the stored uploads, exactly as wm_same_round does
    fake = SimpleNamespace(
        cfg=SimpleNamespace(rho=dump["rho"], server_lr=dump["server_lr"],
                            wm_mode="identity", alg="fedavg"),
        state={k: v.detach().clone().to(dev) for k, v in dump["global"].items()},
        model=copy.deepcopy(model_t),
    )
    res_clients = {
        "selected_clients": list(dump["selected"]),
        "models": {cid: {k: v.to(dev) for k, v in st.items()}
                   for cid, st in dump["clients"].items()},
    }
    Server._aggregate_fedavg(fake, res_clients)

    frozen = copy.deepcopy(model_t)
    frozen.load_state_dict({k: v.to(dev) for k, v in fake.state.items()})
    frozen.eval()

    rows = []
    for r in range(args.repeats):
        loss, acc, std = evaluate_state(frozen, dataset, cfg)
        rows.append({"repeat": r, "test_loss": loss, "test_acc": acc, "test_acc_std": std})
        print(f"repeat {r}: loss {loss:.10f}  acc {acc:.12f}  std {std:.10f}", flush=True)

    losses = np.array([x["test_loss"] for x in rows])
    accs = np.array([x["test_acc"] for x in rows])
    out = {
        "dump": os.path.abspath(args.dump),
        "dir_res": dir_res,
        "round": int(dump["round"]),
        "n_clients": len(dump["selected"]),
        "repeats": args.repeats,
        "per_repeat": rows,
        "loss_max_minus_min": float(losses.max() - losses.min()),
        "loss_std": float(losses.std()),
        "acc_max_minus_min": float(accs.max() - accs.min()),
        "acc_std": float(accs.std()),
        "why": ("the evaluation loop runs the network forward with non-deterministic "
                "cuDNN kernels / atomics, so the same state gives a loss that wobbles "
                "at the 1e-3 level; any loss difference below loss_max_minus_min "
                "cannot be attributed to the aggregation"),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "per_repeat"}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
