"""Same-round counterfactual: FedAvg vs FedAvg+weight-matching on identical inputs.

Reads the snapshot written by ``--dump_rounds`` (global model ``theta_t`` plus
every client upload of that round) and rebuilds *both* aggregations from that one
snapshot, so the only difference is the alignment step.  Each resulting model is
evaluated with the same metric as the training loop (``fed.federate.cal_loss`` on
the pooled client train split, mean of per-client test accuracies).

Usage::

    python tools/wm_same_round.py --dump <dir_res>/dumps/round_1.pt \
        --dump <dir_res>/dumps/round_250.pt --out <json>
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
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
from fed.wm import moe_prefixes  # noqa: E402


def build_model(cfg, device):
    """``init_model`` also creates a results folder, so build the network directly."""
    model = build_vit_moe(cfg)
    model.loss = get_loss_func(cfg)  # ``cal_loss`` calls ``model.loss(...)``
    return model.to(device)


def evaluate_state(model, dataset, cfg):
    model.eval()
    loss = float(cal_loss(cfg, model, dataset))
    accus = cal_client_test_accu(cfg, model, dataset)
    return loss, float(np.mean(accus)), float(np.std(accus))


def fake_server(dump, model, mode):
    cfg = SimpleNamespace(rho=dump["rho"], server_lr=dump["server_lr"], wm_mode=mode, alg="wmed")
    device = next(model.parameters()).device
    state = {k: v.detach().clone().to(device) for k, v in dump["global"].items()}
    return SimpleNamespace(cfg=cfg, state=state, model=model)


def load_cfg_from_dump(dump_path):
    """``<dir_res>/config.yaml`` lives next to ``<dir_res>/dumps/``."""
    dir_res = os.path.dirname(os.path.dirname(os.path.abspath(dump_path)))
    cfg_path = os.path.join(dir_res, "config.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"missing {cfg_path}")
    return OmegaConf.load(cfg_path), dir_res


def run_one(dump_path, dataset, cfg, device):
    dump = torch.load(dump_path, map_location="cpu", weights_only=False)
    model_t = build_model(cfg, device)

    def with_state(state):
        model = copy.deepcopy(model_t)
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        return model

    res_clients = {
        "selected_clients": list(dump["selected"]),
        "models": {
            cid: {k: v.to(device) for k, v in st.items()} for cid, st in dump["clients"].items()
        },
    }

    out = {"dump": dump_path, "round": int(dump["round"]), "n_clients": len(dump["selected"])}

    # 0) the shared starting point
    t0 = time.perf_counter()
    loss_t, acc_t, std_t = evaluate_state(with_state(dump["global"]), dataset, cfg)
    out["theta_t"] = {"test_loss": loss_t, "test_acc": acc_t, "test_acc_std": std_t}

    # 1) plain FedAvg
    srv_a = fake_server(dump, copy.deepcopy(model_t), "identity")
    t0 = time.perf_counter()
    Server._aggregate_fedavg(srv_a, res_clients)
    out["fedavg_aggregate_s"] = time.perf_counter() - t0
    loss_a, acc_a, std_a = evaluate_state(
        with_state({k: v.cpu() for k, v in srv_a.state.items()}), dataset, cfg
    )
    out["fedavg"] = {"test_loss": loss_a, "test_acc": acc_a, "test_acc_std": std_a}

    # 2) FedAvg after weight matching
    srv_b = fake_server(dump, copy.deepcopy(model_t), "match")
    wm = FedAvgWM(srv_b.cfg, srv_b.model)
    t0 = time.perf_counter()
    wm.aggregate(srv_b, res_clients)
    out["wmed_aggregate_s"] = time.perf_counter() - t0
    out["wmed_stats"] = {
        k: v for k, v in wm.last_stats.items() if not isinstance(v, (list, dict))
    }
    n_exp = max(int(wm.last_stats.get("expert_perm_total", 0)), 1)
    n_h_exp = max(int(wm.last_stats.get("hidden_expert_total", 0)), 1)
    n_h_unit = max(int(wm.last_stats.get("hidden_unit_total", 0)), 1)
    out["wmed_stats"].update(
        {
            "expert_perm_nonid_pct": 100.0 * wm.last_stats.get("expert_perm_nonidentity", 0) / n_exp,
            "hidden_expert_nonid_pct": 100.0
            * wm.last_stats.get("hidden_expert_nonidentity", 0)
            / n_h_exp,
            "hidden_unit_moved_pct": 100.0 * wm.last_stats.get("hidden_unit_moved", 0) / n_h_unit,
        }
    )
    loss_b, acc_b, std_b = evaluate_state(
        with_state({k: v.cpu() for k, v in srv_b.state.items()}), dataset, cfg
    )
    out["wmed"] = {"test_loss": loss_b, "test_acc": acc_b, "test_acc_std": std_b}

    # 3) how much did the alignment move the aggregate?
    max_state_diff = max(
        float((srv_a.state[k] - srv_b.state[k]).abs().max())
        for k in srv_a.state
        if srv_a.state[k].is_floating_point()
    )
    rel = float(
        np.linalg.norm(
            torch.cat([(srv_a.state[k] - srv_b.state[k]).flatten() for k in srv_a.state
                       if srv_a.state[k].is_floating_point()]).cpu().numpy()
        )
        / max(
            np.linalg.norm(
                torch.cat([(srv_a.state[k] - dump["global"][k].to(srv_a.state[k].device)).flatten()
                           for k in srv_a.state if srv_a.state[k].is_floating_point()]).cpu().numpy()
            ),
            1e-12,
        )
    )
    out["max_abs_state_diff"] = max_state_diff
    out["relative_aggregate_change"] = rel
    out["delta_acc_pp"] = 100.0 * (acc_b - acc_a)
    out["delta_loss"] = loss_b - loss_a
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", action="append", required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    cfg, dir_res = load_cfg_from_dump(args.dump[0])
    if not torch.cuda.is_available():
        args.device = "cpu"
    cfg.device = args.device

    print(f"[same-round] cfg from {dir_res}, device={cfg.device}", flush=True)
    dataset = init_dataset(cfg)
    # the dump stores the exact aggregation weights used by the run
    first = torch.load(args.dump[0], map_location="cpu", weights_only=False)
    cfg.rho = first["rho"]
    print(f"[same-round] dataset ready: m={cfg.m} train={cfg.data_train} test={cfg.data_test}",
          flush=True)

    rows = []
    for path in args.dump:
        row = run_one(path, dataset, cfg, args.device)
        rows.append(row)
        print(
            f"round {row['round']:>4d} | theta_t acc {row['theta_t']['test_acc']:.4f} | "
            f"FedAvg {row['fedavg']['test_acc']:.4f} (loss {row['fedavg']['test_loss']:.4f}) | "
            f"WM+FedAvg {row['wmed']['test_acc']:.4f} (loss {row['wmed']['test_loss']:.4f}) | "
            f"delta {row['delta_acc_pp']:+.3f}pp | expert nonid "
            f"{row['wmed_stats']['expert_perm_nonid_pct']:.2f}% | hidden moved "
            f"{row['wmed_stats']['hidden_unit_moved_pct']:.4f}%",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
