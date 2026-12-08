"""Diagnose why FedAvg stalls: quantify update cancellation in one round.

Runs the round-1 client set of an existing official-protocol run, rebuilds the
same initial model, and measures how much of the local update signal survives
averaging. Read-only with respect to the training tree (writes nothing).
"""

import copy
import hashlib
import os
import re
import sys
import time

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from fed.client import Clients, init_data_loader, init_optimizer
from fed.dataset import DatasetSplit, init_dataset
from fed.federate import evaluate_server_test, prepare_server_test_loader
from fed.server import Server
from utils.utils import select_device, set_seed


def load_round_clients(log_path, round_t=1):
    """Parse the client ids logged for one round."""
    pat = re.compile(rf"^Clients\[{round_t}\]:\s*(.+)$")
    with open(log_path) as fh:
        for line in fh:
            m = pat.match(line.strip())
            if m:
                return [int(x) for x in m.group(1).strip().split(",") if x]
    raise RuntimeError(f"round {round_t} client ids not found in {log_path}")


def digest_state(state):
    """SHA-256 over sorted (name, tensor) pairs, matching the run logs."""
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    cfg_path = sys.argv[1]
    log_path = sys.argv[2]
    n_clients = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    cfg = OmegaConf.create(yaml.safe_load(open(cfg_path)))
    cfg.dir_res = "/tmp/diag_updates_out"
    os.makedirs(cfg.dir_res, exist_ok=True)

    set_seed(cfg.seed)
    select_device(cfg)
    dataset = init_dataset(cfg)
    server = Server(cfg)
    print(f"init digest      : {digest_state(server.state)}")

    ids = load_round_clients(log_path, round_t=1)[:n_clients]
    print(f"diagnosing round 1 with {len(ids)} clients")

    clients = Clients(cfg, dataset)
    global_state = {k: v.detach().cpu().clone() for k, v in server.state.items()}
    names = [k for k in global_state if global_state[k].is_floating_point()]
    n_params = sum(global_state[k].numel() for k in names)
    print(f"floating params  : {n_params:,} across {len(names)} tensors")

    deltas = []
    deep_copy_s = 0.0
    train_s = 0.0
    per_client_steps = []

    for idx, cid in enumerate(ids):
        t0 = time.time()
        model_i = copy.deepcopy(server.model).train()
        deep_copy_s += time.time() - t0

        split = DatasetSplit(dataset, cid)
        loader = init_data_loader(cfg, split)
        optimizer = init_optimizer(cfg, model_i, 1)
        t0 = time.time()
        steps = 0
        for _ in range(int(cfg.E)):
            for batch in loader:
                data, labels = batch[0].to(cfg.device), batch[1].to(cfg.device)
                model_i.zero_grad()
                pred = model_i(data)
                loss = model_i.loss(pred, labels)
                loss.backward()
                optimizer.step()
                steps += 1
        train_s += time.time() - t0
        per_client_steps.append(steps)

        local = model_i.state_dict()
        chunks = [
            (global_state[k] - local[k].detach().cpu()).reshape(-1) for k in names
        ]
        deltas.append(torch.cat(chunks))
        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1}/{len(ids)} clients done")

    D = torch.stack(deltas, dim=0)  # (clients, params)
    mean_vec = D.mean(dim=0)
    norms = D.norm(dim=1)

    print("\n--- signal survival ---")
    print(f"mean of ||delta_i||          : {norms.mean():.6f}")
    print(f"||mean_i delta_i||           : {mean_vec.norm():.6f}")
    ratio = float(mean_vec.norm() / norms.mean())
    print(f"retention ratio              : {ratio:.4f}  ({100 * ratio:.1f}% of signal survives)")
    print(f"coherence factor 1/sqrt(n)   : {1 / np.sqrt(len(ids)):.4f}")

    cos_with_mean = torch.nn.functional.cosine_similarity(D, mean_vec.expand_as(D), dim=1)
    print(f"cos(delta_i, mean)  mean {cos_with_mean.mean():.4f} | median {cos_with_mean.median():.4f}"
          f" | min {cos_with_mean.min():.4f} | max {cos_with_mean.max():.4f}")

    rng = np.random.default_rng(0)
    n_pairs = 2000
    i_idx = rng.integers(0, len(ids), n_pairs)
    j_idx = rng.integers(0, len(ids), n_pairs)
    keep = i_idx != j_idx
    i_idx, j_idx = i_idx[keep], j_idx[keep]
    Dn = D / norms.unsqueeze(1)  # unit-norm rows, cosine == dot product
    pair_cos = torch.empty(len(i_idx))
    chunk = 32
    for start in range(0, len(i_idx), chunk):
        stop = min(start + chunk, len(i_idx))
        pair_cos[start:stop] = (Dn[i_idx[start:stop]] * Dn[j_idx[start:stop]]).sum(dim=1)
    del Dn
    print(f"pairwise cos        mean {pair_cos.mean():.4f} | median {pair_cos.median():.4f}"
          f" | p10 {pair_cos.quantile(0.1):.4f} | p90 {pair_cos.quantile(0.9):.4f}"
          f" | negative {(pair_cos < 0).float().mean() * 100:.1f}%")

    print("\n--- per-tensor retention (worst 6) ---")
    stats = []
    offset = 0
    for k in names:
        n = global_state[k].numel()
        sub = D[:, offset:offset + n]
        r = float(sub.mean(dim=0).norm() / sub.norm(dim=1).mean())
        stats.append((r, k, n))
        offset += n
    for r, k, n in sorted(stats)[:6]:
        print(f"  {r:6.4f}  {k:<45s} ({n:,})")
    print("  --- best 3 ---")
    for r, k, n in sorted(stats)[-3:]:
        print(f"  {r:6.4f}  {k:<45s} ({n:,})")

    print("\n--- timing ---")
    total = deep_copy_s + train_s
    print(f"deepcopy total {deep_copy_s:.2f}s ({100 * deep_copy_s / total:.1f}%)"
          f" | local train total {train_s:.2f}s ({100 * train_s / total:.1f}%)")
    print(f"per-client train {train_s / len(ids):.3f}s | steps/client mean {np.mean(per_client_steps):.2f}")

    print("\n--- sanity: apply FedAvg update and score on official test ---")
    new_state = dict(global_state)
    off = 0
    for k in names:
        n = global_state[k].numel()
        new_state[k] = (global_state[k] - mean_vec[off:off + n].reshape(global_state[k].shape)).to(cfg.device)
        off += n
    server.model.load_state_dict(new_state)
    server.state = server.model.state_dict()
    prepare_server_test_loader(cfg, server, dataset)
    log = type("L", (), {"info": lambda self, msg: None})()
    loss = evaluate_server_test(cfg, server, dataset, log, phase="diag", round_t=1, run_time=0.0)
    print(f"one-step FedAvg (server_lr=1.0) -> test loss {loss:.4f}")


if __name__ == "__main__":
    main()
