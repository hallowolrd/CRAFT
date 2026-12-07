"""Training loop with per-round timing, used only by the ViT-MoE transfer experiment.

The algorithm behaviour is identical to ``fed.federate.FL_train``; the only
difference is that instrumentation is attached:

* wall-clock cost of the local-training phase and of the server aggregation phase
  are recorded separately for every round;
* per-round weight-matching statistics (fraction of non-identity expert and
  hidden-unit permutations) are recorded when ``--alg wmed`` is used;
* a tidy per-round CSV (``0_rounds.csv``) is rewritten after every evaluation;
* ``--dump_rounds`` snapshots the global model *before* aggregation together with
  every client upload of that round, so the same-round counterfactual can be run
  later on exactly identical inputs.

The original loop is left untouched so previously reproduced numbers stay
reproducible.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from fed.federate import evaluate, prepare
from utils.utils import plot_acc_loss

CSV_COLUMNS = [
    "round",
    "test_loss",
    "test_acc",
    "test_acc_std",
    "train_time_s",
    "aggregate_time_s",
    "wm_match_time_s",
    "wm_expert_nonid_frac",
    "wm_hidden_expert_nonid_frac",
    "wm_hidden_unit_moved_frac",
    "wm_hungarian_solves",
]


def _rounds_of(cfg) -> set:
    raw = getattr(cfg, "dump_rounds", None)
    if not raw:
        return set()
    return {int(chunk) for chunk in str(raw).split(",") if chunk.strip()}


def _dump_round(cfg, server, res_clients, round_t, wanted, log) -> None:
    """Snapshot ``theta_t`` plus all client uploads of this round."""
    if int(round_t) not in wanted:
        return
    out_dir = os.path.join(cfg.dir_res, "dumps")
    os.makedirs(out_dir, exist_ok=True)
    selected = [int(c) for c in res_clients["selected_clients"]]
    payload = {
        "round": int(round_t),
        "global": {k: v.detach().to("cpu", copy=True) for k, v in server.state.items()},
        "clients": {
            int(cid): {
                k: v.detach().to("cpu", copy=True) for k, v in res_clients["models"][cid].items()
            }
            for cid in selected
        },
        "selected": selected,
        "rho": {int(c): float(cfg.rho[c]) for c in selected},
        "server_lr": float(getattr(cfg, "server_lr", 1.0)),
        "alg": str(cfg.alg),
        "seed": int(getattr(cfg, "seed", -1)),
    }
    path = os.path.join(out_dir, f"round_{int(round_t)}.pt")
    torch.save(payload, path)
    log.info(f"  [dump] round {round_t}: theta_t + {len(selected)} client uploads -> {path}")


def _write_csv(cfg, rows) -> None:
    path = os.path.join(cfg.dir_res, "0_rounds.csv")
    with open(path, "w", newline="") as f:
        f.write(",".join(CSV_COLUMNS) + "\n")
        for row in rows:
            f.write(",".join("" if v is None else str(v) for v in row) + "\n")


def FL_train_timed(cfg, server, clients, dataset):
    """Run federated training while recording per-round train and aggregate time."""
    res_dict, res_path, log = prepare(cfg, clients, server, dataset)
    train_start_time = time.time()
    log.info(f"\n-----Start training ({cfg.device})-----")
    wanted_dumps = _rounds_of(cfg)
    if wanted_dumps:
        log.info(f"will snapshot rounds {sorted(wanted_dumps)}")
    csv_rows = []

    for t in range(0, cfg.T + 1):
        phase_start = time.perf_counter()

        selected_clients = np.asarray(server.select_clients(frac=cfg.frac), dtype=np.int64)
        if hasattr(server, "last_wm_stats"):
            server.last_wm_stats = None
        res_clients = clients.local_update(server.model, selected_clients, t)
        train_elapsed = time.perf_counter() - phase_start

        # Snapshot before aggregation: server.state is still theta_t here.
        _dump_round(cfg, server, res_clients, t, wanted_dumps, log)

        aggregate_start = time.perf_counter()
        server.aggregate(res_clients)
        aggregate_elapsed = time.perf_counter() - aggregate_start

        res_dict["train_time_s"].append(float(train_elapsed))
        res_dict["aggregate_time_s"].append(float(aggregate_elapsed))

        wm_stats = getattr(server, "last_wm_stats", None) or {}
        n_expert = max(int(wm_stats.get("expert_perm_total", 0)), 1)
        n_hidden_expert = max(int(wm_stats.get("hidden_expert_total", 0)), 1)
        n_hidden_unit = max(int(wm_stats.get("hidden_unit_total", 0)), 1)
        wm_row = {
            "wm_match_time_s": (
                f"{wm_stats['wm_match_time_s']:.4f}" if "wm_match_time_s" in wm_stats else ""
            ),
            "wm_expert_nonid_frac": (
                f"{100.0 * wm_stats.get('expert_perm_nonidentity', 0) / n_expert:.4f}"
                if wm_stats
                else ""
            ),
            "wm_hidden_expert_nonid_frac": (
                f"{100.0 * wm_stats.get('hidden_expert_nonidentity', 0) / n_hidden_expert:.4f}"
                if wm_stats
                else ""
            ),
            "wm_hidden_unit_moved_frac": (
                f"{100.0 * wm_stats.get('hidden_unit_moved', 0) / n_hidden_unit:.6f}"
                if wm_stats
                else ""
            ),
            "wm_hungarian_solves": (
                str(int(wm_stats.get("hungarian_solves", 0))) if wm_stats else ""
            ),
        }

        if t % cfg.save_freq == 0 or t in [1, cfg.T]:
            eval_start = time.perf_counter()
            run_time = (time.time() - train_start_time) / 60
            loss = evaluate(cfg, server, dataset, res_dict, log, round_t=t, run_time=run_time)
            res_dict["eval_time_s"].append(float(time.perf_counter() - eval_start))
            csv_rows.append(
                [
                    t,
                    f"{res_dict['loss'][-1]:.6f}",
                    f"{res_dict['accu_test'][-1]:.6f}",
                    f"{res_dict['accu_test_std'][-1]:.6f}",
                    f"{train_elapsed:.4f}",
                    f"{aggregate_elapsed:.4f}",
                    wm_row["wm_match_time_s"],
                    wm_row["wm_expert_nonid_frac"],
                    wm_row["wm_hidden_expert_nonid_frac"],
                    wm_row["wm_hidden_unit_moved_frac"],
                    wm_row["wm_hungarian_solves"],
                ]
            )
            _write_csv(cfg, csv_rows)
            if cfg.plot:
                plot_acc_loss(cfg, res_path)
            if np.isnan(loss):
                log.info(f"Early stop due to the loss explosion at round {t}.")
                break

    log.info("-----End training-----")
