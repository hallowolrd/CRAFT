"""CPU regression test on synthetic images. No downloads or external services."""

import argparse
import csv
import json
import pickle
import random
import tempfile
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))
sys.path.insert(0, str(ROOT))

import base
import expert_craft
from diagnostics import expert_diagnostics as diag
import numpy as np
import torch
from torchvision import transforms


def run(root, enabled, mode):
    cfg = base.load_cfg(
        argparse.Namespace(
            cfg=str(
                Path(__file__).resolve().parents[1]
                / "cfgs/cifar10_switch_vit_official.yaml"
            )
        ),
        algorithm_name="expert_craft",
    )
    cfg.update(
        {
            "device": "cpu",
            "output_dir": root,
            "m": 6,
            "frac": 4,
            "T": 3,
            "dim": 8,
            "depth": 2,
            "moe_layers": [0, 1],
            "input_size": 8,
            "patch_size": 4,
            "num_classes": 2,
            "bs": 4,
            "mlp_ratio": 2,
            "expert_rho_mode": mode,
            "diag_images": 12,
            "diag_min": 1,
            "diag_cap": 10,
            "log_expert_dispatch": mode == "activation_count",
        }
    )
    if enabled:
        cfg.expert_diagnostics = True
    base.set_seed(cfg.seed)
    x = np.random.randint(0, 256, (64, 8, 8, 3), dtype=np.uint8)
    y = np.arange(64) % 2
    train = base.ArrayDataset(
        x[:48],
        y[:48],
        transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()]),
    )
    test = base.ArrayDataset(x[48:], y[48:], transforms.ToTensor())
    data = {
        "train": train,
        "test": test,
        "server_test": test,
        "split_dict": {"train": dict(enumerate(np.array_split(np.arange(48), 6)))},
    }
    cfg.sample_weights = base.cal_sample_weights(cfg, data)
    cfg.data_train, cfg.data_test = len(train), len(test)
    server = base.Server(cfg, expert_craft.build_aggregator)
    clients = base.Clients(cfg, data)
    history = []
    aggregate = server.aggregate

    def record(res):
        aggregate(res)
        history.append(
            (
                res["selected_clients"],
                [
                    x.clone()
                    for x in [
                        *server.state.values(),
                        *server.algorithm.previous_expert_updates.values(),
                    ]
                ],
            )
        )

    server.aggregate = record
    base.FL_train(cfg, server, clients, data)
    folder = Path(cfg.dir_res) / "diagnostics"
    assert folder.exists() == enabled
    if enabled:

        def rows(name):
            with (folder / (name + ".csv")).open() as f:
                return list(csv.DictReader(f))

        assert len(rows("routing_diagnostics")) == 4 * 2 * 2 * 4
        assert len(rows("functional_diagnostics")) == 3 * 2 * 2 * 4 * 3
        pairs = rows("coactivation_diagnostics")
        assert len(pairs) == 3 * 2 * 2 * 6
        assert any(int(r["valid"]) > 0 for r in pairs)
        assert (
            sum(int(r["available"]) for r in pairs if r["scope"] == "cls") == 3 * 2 * 12
        )
        assert len(rows("candidate_losses")) == 3
        ids = json.loads((folder / "probes.json").read_text())
        assert not set(ids["loss"]) & set(ids["feature"])
    return (
        history,
        torch.get_rng_state(),
        pickle.dumps((random.getstate(), np.random.get_state())),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert diag.jsd([1, 0], [0, 1]) == 1
    assert diag.jsd([1, 2], [1, 2]) == 0
    assert (
        diag.interaction(
            np.array([[20, -16], [-16, 20]]),
            np.full((2, 2), 4.0),
            np.triu_indices(2, 1),
        )["compensation"]
        == 1
    )
    with tempfile.TemporaryDirectory() as root:
        for mode in ("sample_count", "activation_count"):
            a, x, p = run(root, False, mode)
            b, y, q = run(root, True, mode)
            assert torch.equal(x, y) and p == q
            for (i, u), (j, v) in zip(a, b, strict=True):
                assert i == j and all(
                    torch.equal(s, t) for s, t in zip(u, v, strict=True)
                )
            print(mode, "PASS")
