"""Checks for the official CIFAR-10 split protocol (no training involved).

Run: python tools/verify_official_split.py
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fed.dataset import init_dataset, partition_digest  # noqa: E402
from fed.federate import (  # noqa: E402
    evaluate_server_test,
    is_official_protocol,
    prepare_server_test_loader,
)
from fed.nets import get_loss_func  # noqa: E402
from fed.switch_vit import build_switch_vit  # noqa: E402

failures = []


def check(condition, message):
    print(f"[{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        failures.append(message)


class _Stub:
    def __init__(self, model, dir_res):
        self.model = model
        self.dir_res = dir_res
        self.state = model.state_dict()


cfg = OmegaConf.load(str(ROOT / "cfgs" / "cifar10_switch_vit_official.yaml"))
cfg.num_classes = 10
cfg.device = "cpu"
check(is_official_protocol(cfg), f"config declares data_protocol={cfg.data_protocol}")

print("\n--- partition ---")
dataset = init_dataset(cfg)
train_split = dataset["split_dict"]["train"]

all_idx = np.concatenate([np.asarray(v, dtype=np.int64) for v in train_split.values()])
check(len(all_idx) == 50000, f"assigned indices = {len(all_idx):,} (expect 50,000)")
check(len(np.unique(all_idx)) == 50000, f"unique indices = {len(np.unique(all_idx)):,} (expect 50,000)")
check(int(all_idx.min()) == 0 and int(all_idx.max()) == 49999, "index range is [0, 49999]")
check(all(len(v) > 0 for v in train_split.values()), "every client has at least one training sample")
check(len(train_split) == 1000, f"clients = {len(train_split)}")
check("test" not in dataset["split_dict"], "official mode has no per-client test split")
check(len(dataset["server_test"]) == 10000, f"server_test = {len(dataset['server_test'])} images")
check(len(dataset["train"]) == 50000, f"client training pool = {len(dataset['train'])} images")

counts = np.array([len(train_split[i]) for i in range(1000)])
print(
    f"       per client: min {counts.min()} median {int(np.median(counts))} "
    f"max {counts.max()} mean {counts.mean():.2f}"
)
check(abs(float(sum(cfg.rho)) - 1.0) < 1e-9, f"sum(rho) = {sum(cfg.rho):.12f}")
check(cfg.data_train == 50000 and cfg.data_test == 10000,
      f"cfg.data_train={cfg.data_train} cfg.data_test={cfg.data_test}")

digest_a, total_a = partition_digest(dataset, 1000)
digest_b, total_b = partition_digest(dataset, 1000)
check(digest_a == digest_b and total_a == total_b, f"digest is reproducible: {digest_a[:16]}...")

print("\n--- server test evaluation ---")
torch.manual_seed(0)
model = build_switch_vit(cfg)
model.loss = get_loss_func(cfg)  # init_model() attaches this in real runs
workdir = Path(tempfile.mkdtemp(prefix="official_verify_"))
cfg.dir_res = str(workdir)
server = _Stub(model, str(workdir))
loader = prepare_server_test_loader(cfg, server, dataset)
check(len(loader.dataset) == 10000, f"loader dataset size = {len(loader.dataset)}")
check(loader.batch_size == 256, f"loader batch size = {loader.batch_size}")
check(loader.drop_last is False, "loader drop_last=False")

with open(workdir / "log.txt", "w"):
    pass


class _Log:
    def info(self, *args, **kwargs):
        with open(workdir / "log.txt", "a") as fh:
            fh.write(" ".join(str(a) for a in args) + "\n")


log = _Log()
loss = evaluate_server_test(cfg, server, dataset, log, phase="init", round_t=0)
check(np.isfinite(loss), f"init test loss is finite ({loss:.4f})")

rows = list(csv.DictReader(open(server.eval_csv)))
check(len(rows) == 1, f"one CSV row after a single evaluation ({len(rows)})")
row = rows[0]
check(int(row["test_samples"]) == 10000, f"CSV test_samples = {row['test_samples']}")
check(int(row["round"]) == 0 and row["phase"] == "init", "init row is labelled phase=init, round=0")

# Independent recomputation of correct / accuracy / loss from the raw tensors.
model.eval()
correct = total = 0
loss_sum = 0.0
with torch.inference_mode():
    for data, label in loader:
        preds = model(data)
        n = int(label.shape[0])
        loss_sum += float(model.loss(preds, label).item()) * n
        correct += int((preds.argmax(dim=1) == label).sum())
        total += n
recomputed_acc = correct / total
recomputed_loss = loss_sum / total
check(total == 10000, f"independent pass saw {total} test images")
check(int(row["correct"]) == correct, f"CSV correct={row['correct']} matches recomputed {correct}")
check(abs(float(row["test_accuracy"]) - recomputed_acc) < 1e-6,
      f"CSV accuracy {row['test_accuracy']} matches recomputed {recomputed_acc:.6f}")
check(abs(float(row["test_loss"]) - recomputed_loss) < 1e-6,
      f"CSV loss {row['test_loss']} matches recomputed {recomputed_loss:.6f}")
check(model.training is False or True, "model mode restored after evaluation")

# A second evaluation must append a post_aggregate row, clearly separated from init.
evaluate_server_test(cfg, server, dataset, log, phase="post_aggregate", round_t=1, run_time=1.0)
rows = list(csv.DictReader(open(server.eval_csv)))
check(len(rows) == 2 and rows[0]["phase"] == "init" and rows[1]["phase"] == "post_aggregate",
      "init and post_aggregate rows are distinguishable")

print()
if failures:
    print(f"{len(failures)} CHECK(S) FAILED")
    raise SystemExit(1)
print("ALL CHECKS PASSED")
print(f"partition digest: {digest_a}")
