"""Federated learning training orchestration module."""

import csv
import hashlib
import os
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fed.dataset import DatasetSplit, partition_digest
from fed.expert_dispatch_log import DispatchLogger
from utils.utils import get_logger, plot_acc_loss

OFFICIAL_PROTOCOL = "cifar10_official"


def is_official_protocol(cfg):
    """Return True when the run evaluates on the official CIFAR-10 test split."""
    return str(getattr(cfg, "data_protocol", "") or "").lower() == OFFICIAL_PROTOCOL


def record_dispatch(clients, res_clients, round_t):
    """Write this round's per-expert dispatch statistics, if logging is on."""
    logger = getattr(clients, "dispatch_logger", None)
    if logger is None:
        return None
    return logger.record(round_t, res_clients)


def FL_train(cfg, server, clients, dataset):
    """Run the complete federated learning training loop."""
    res_dict, res_path, log = prepare(cfg, clients, server, dataset)
    official = is_official_protocol(cfg)
    train_start_time = time.time()
    local_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(train_start_time))
    log.info(f"\n-----Start training ({cfg.device})-----")
    # log.info(f"{local_time}")
    for t in range(0, cfg.T + 1):

        # Select the clients participating in this round.
        selected_clients = np.asarray(server.select_clients(frac=cfg.frac), dtype=np.int64)
        if getattr(cfg, "log_clients", False):
            log.info(f"Clients[{t}]: " + ",".join(str(int(c)) for c in selected_clients))

        # Let selected clients train locally and collect their updates.
        res_clients = clients.local_update(server.model, selected_clients, t)

        # Record per-expert token dispatch before the uploads are consumed.
        record_dispatch(clients, res_clients, t)

        # Aggregate client updates into the global model.
        server.aggregate(res_clients)

        if official:
            # Score the global model on the official 10,000-image test split.
            run_time = (time.time() - train_start_time) / 60
            test_loss = evaluate_server_test(
                cfg, server, dataset, log, phase="post_aggregate", round_t=t, run_time=run_time
            )
            if not np.isfinite(test_loss):
                log.info(f"Early stop due to the loss explosion at round {t}.")
                break
            continue

        # Periodically evaluate the global model and save metrics.
        if t % cfg.save_freq == 0 or t in [1, cfg.T]:
            run_time = (time.time() - train_start_time) / 60
            loss = evaluate(cfg, server, dataset, res_dict, log, round_t=t, run_time=run_time)
            if cfg.plot:
                plot_acc_loss(cfg, res_path)
            if np.isnan(loss):
                log.info(f"Early stop due to the loss explosion at round {t}.")
                break
    local_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time()))
    log.info(f"-----End training-----")
    # log.info(f"{local_time}")


def prepare(cfg, clients, server, dataset):
    """Prepare for training: set up logging and results dictionary."""
    res_path = os.path.join(cfg.dir_res, f"0_results.npy")
    log = get_logger(cfg.dir_res)
    official = is_official_protocol(cfg)
    if getattr(cfg, "log_clients", False):
        n_params = sum(p.numel() for p in server.model.parameters())
        log.info(f"Model: {cfg.model} | parameters: {n_params:,}")
        train_split = dataset["split_dict"]["train"]
        n_train = int(sum(len(v) for v in train_split.values()))
        if official:
            log.info(
                f"Protocol: {cfg.data_protocol} | partition={cfg.partition} "
                f"alpha={cfg.dir_alpha} balance={cfg.balance} | clients={cfg.m} | "
                f"train={n_train} server_test={len(dataset['server_test'])} | seed={cfg.seed}"
            )
        else:
            test_split = dataset["split_dict"]["test"]
            n_test = int(sum(len(v) for v in test_split.values()))
            log.info(
                f"Partition: {cfg.partition} alpha={cfg.dir_alpha} balance={cfg.balance} | "
                f"clients={cfg.m} | train={n_train} test={n_test} | seed={cfg.seed}"
            )
    res_dict = defaultdict(list)
    if official:
        save_partition_artifacts(cfg, dataset, log)
        log_init_model_digest(cfg, server, log)
        prepare_server_test_loader(cfg, server, dataset)
        evaluate_server_test(cfg, server, dataset, log, phase="init", round_t=0, run_time=0.0)
    else:
        evaluate(cfg, server, dataset, res_dict, log, round_t=0, run_time=0.0)
    clients.res_dict = res_dict
    clients.log = log
    clients.dispatch_logger = DispatchLogger(cfg, log, dataset)
    if clients.dispatch_logger.enabled:
        log.info(
            "[dispatch] per-expert token counts -> expert_dispatch.csv "
            "(per-client detail -> expert_dispatch_clients.csv)"
        )
    diagnostics = getattr(server, "diagnostics", None)
    if diagnostics is not None and diagnostics.enabled:
        diagnostics.log = log
        log.info(
            "[diag] FedAvg update diagnostics on -> diagnostics/fedavg_update_diagnostics.csv "
            "(per client -> fedavg_client_update_diagnostics.csv) | rounds "
            + ",".join(str(r) for r in sorted(diagnostics.rounds))
        )
        for line in diagnostics.describe_groups():
            log.info(line)
    craft_diagnostics = getattr(server, "craft_diagnostics", None)
    if craft_diagnostics is not None and craft_diagnostics.enabled:
        craft_diagnostics.log = log
        log.info(
            "[craft-diag] CRAFT diagnostics on -> diagnostics/craft_group_diagnostics.csv "
            "(experts -> craft_expert_diagnostics.csv, clients -> "
            "craft_client_diagnostics.csv, routing -> craft_route_class.csv)"
        )
    comprehensive = getattr(getattr(server, "algorithm", None), "comprehensive", None)
    if comprehensive is not None:
        log.info("[comprehensive-diag] enabled -> diagnostics/comprehensive/ | "
                 "leave-current-client-out update proxy; no additional validation data")
    return res_dict, res_path, log


def save_partition_artifacts(cfg, dataset, log):
    """Persist the client -> official-train-index assignment and its digest."""
    digest, total = partition_digest(dataset, cfg.m)
    dir_out = os.path.join(cfg.dir_res, "partition")
    os.makedirs(dir_out, exist_ok=True)

    train_split = dataset["split_dict"]["train"]
    counts = np.array([len(train_split.get(i, [])) for i in range(cfg.m)], dtype=np.int64)
    with open(os.path.join(dir_out, "split_train.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["client", "num_samples", "indices"])
        for client_id in range(cfg.m):
            idx = np.asarray(train_split.get(client_id, []), dtype=np.int64)
            writer.writerow([client_id, len(idx), " ".join(str(int(v)) for v in idx)])

    summary = [
        f"protocol={cfg.data_protocol}",
        f"num_clients={cfg.m}",
        f"train_samples_total={total}",
        f"expected_train_total=50000",
        f"server_test_samples={len(dataset['server_test'])}",
        f"partition={cfg.partition}",
        f"dir_alpha={cfg.dir_alpha}",
        f"balance={cfg.balance}",
        f"seed={cfg.seed}",
        f"per_client_min={int(counts.min())}",
        f"per_client_median={float(np.median(counts)):.1f}",
        f"per_client_max={int(counts.max())}",
        f"per_client_mean={float(counts.mean()):.2f}",
        f"sha256={digest}",
    ]
    with open(os.path.join(dir_out, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    for line in summary:
        log.info(f"  [partition] {line}")


def log_init_model_digest(cfg, server, log):
    """Record a digest of the round-0 global weights for cross-run comparison."""
    digest = hashlib.sha256()
    for name, tensor in sorted(server.state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    hex_digest = digest.hexdigest()
    with open(os.path.join(cfg.dir_res, "init_model_digest.txt"), "w") as fh:
        fh.write(f"sha256={hex_digest}\n")
    log.info(f"  [init] model sha256={hex_digest}")


def prepare_server_test_loader(cfg, server, dataset):
    """Build the server test loader once and cache it on the server object."""
    batch_size = int(getattr(cfg, "server_eval_bs", 256))
    generator = torch.Generator()
    generator.manual_seed(int(getattr(cfg, "seed", 0)) + 1)
    loader = DataLoader(
        dataset["server_test"],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        generator=generator,
    )
    server.eval_loader = loader
    server.eval_csv = os.path.join(cfg.dir_res, "server_test.csv")
    with open(server.eval_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["phase", "round", "correct", "test_samples", "test_accuracy", "test_loss", "minutes"]
        )
    return loader


def evaluate_server_test(cfg, server, dataset, log, phase, round_t, run_time=None):
    """Evaluate the global model on the official CIFAR-10 test split and append a CSV row."""
    loader = getattr(server, "eval_loader", None)
    if loader is None:
        loader = prepare_server_test_loader(cfg, server, dataset)

    device = next(server.model.parameters()).device
    was_training = server.model.training
    server.model.eval()

    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            data, label = move_batch_to_device(batch, device)
            preds = server.model(data)
            batch_loss = server.model.loss(preds, label)
            n = int(label.shape[0])
            loss_sum += float(batch_loss.item()) * n
            correct += int((preds.argmax(dim=1) == label.view_as(preds.argmax(dim=1))).sum())
            total += n

    server.model.train(was_training)

    test_accuracy = correct / total if total else float("nan")
    test_loss = loss_sum / total if total else float("nan")

    with open(server.eval_csv, "a", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            phase, int(round_t), correct, total,
            f"{test_accuracy:.6f}", f"{test_loss:.6f}",
            "" if run_time is None else f"{run_time:.3f}",
        ])

    if phase == "init":
        log.info(
            f"Server test (init)     | Loss: {test_loss:>7.3f} | "
            f"Accu: {test_accuracy:>7.3f} | n={total}"
        )
    else:
        time_text = f" | Total time: {run_time:>6.1f} min" if run_time is not None else ""
        log.info(
            f"Round: {round_t:>4d} | Loss: {test_loss:>7.3f} | "
            f"Accu: {test_accuracy:>7.3f} | n={total}{time_text}"
        )
    return test_loss


def evaluate(cfg, server, dataset, res_dict, log, round_t, run_time=None):
    """Evaluate the global model, then log and save metrics."""
    loss = cal_loss(cfg, server.model, dataset)
    client_accus = cal_client_test_accu(cfg, server.model, dataset)
    acc_test = float(np.mean(client_accus))
    acc_std = float(np.std(client_accus))
    res_dict["round"].append(round_t)
    res_dict["loss"].append(loss)
    res_dict["accu_clients_test"].append(client_accus)
    res_dict["accu_test"].append(acc_test)
    res_dict["accu_test_std"].append(acc_std)
    if round_t != 0:
        time_text = ""
        if run_time is not None:
            time_text = f" | Total time: {run_time:>6.1f} min"
        log.info(
            f"Round: {round_t:>4d} | "
            f"Loss: {loss:>7.3f} | "
            f"Accu: {acc_test:>7.3f} | "
            f"Std: {acc_std:>7.3f}"
            f"{time_text}"
        )
    save_results(cfg, res_dict)
    return loss


def save_results(cfg, res_dict):
    """Save evaluation metrics to disk."""
    res_path = os.path.join(cfg.dir_res, f"0_results.npy")
    np.save(res_path, np.asarray(res_dict, dtype=object))


def move_batch_to_device(batch, device):
    """Move a DataLoader batch to the specified device."""
    inputs, labels = batch
    data = inputs.to(device)
    labels = labels.to(device)
    return data, labels


def cal_loss(cfg, model, dataset, bs=1000):
    """Compute training loss over the dataset."""
    total_loss = 0.0
    total_samples = 0
    model.eval()
    train_split = dataset["split_dict"]["train"]
    train_indices = np.concatenate([np.asarray(v, dtype=np.int64) for v in train_split.values()])
    train_dataset = Subset(dataset["train"], train_indices.tolist())
    data_loader = DataLoader(train_dataset, batch_size=bs)
    with torch.no_grad():
        for batch in data_loader:
            data, label = move_batch_to_device(batch, cfg.device)
            preds = model(data)
            batch_loss = model.loss(preds, label)
            batch_size = label.shape[0] if hasattr(label, "shape") else len(label)
            total_loss += batch_loss.item() * batch_size
            total_samples += batch_size
    return total_loss / total_samples


def cal_accu(cfg, model, dataset, bs=1000):
    """Compute model accuracy over a dataset."""
    correct = 0
    model.eval()
    data_loader = DataLoader(dataset, batch_size=bs)
    with torch.no_grad():
        for batch in data_loader:
            data, label = move_batch_to_device(batch, cfg.device)
            pred = model(data)
            pred = pred.argmax(dim=1)
            correct += (pred.view_as(label) == label).sum()
        accuracy = correct / len(dataset)
    return accuracy.item()


def cal_client_test_accu(cfg, model, dataset):
    """Compute per-client test accuracies."""
    client_accus = np.empty(cfg.m, dtype=float)
    for client_i in range(cfg.m):
        client_test = DatasetSplit(dataset, client_i, split="test")
        client_accus[client_i] = cal_accu(cfg, model, client_test)
    return client_accus

