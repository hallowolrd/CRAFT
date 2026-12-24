"""Offline regression checks for the shared communication-round LR schedule."""
import csv
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
import expert_craft
import expert_fedavg
import expert_manifold


def config(monkeypatch, *options):
    monkeypatch.setattr(sys, "argv", ["entry", "--dataset", "sst2", "--optimizer", "sgd",
                                      "--lr", "0.005", "--T", "500", *options])
    return base.load_cfg(base.args_parser(), algorithm_name="expert_e7")


def test_default_and_yaml_override(monkeypatch, tmp_path):
    cfg = config(monkeypatch)
    assert cfg.lr_schedule == "exp"
    for t in (0, 1, 250, 500):
        assert base.resolve_round_lr(cfg, t) == pytest.approx(.005 * .999 ** max(t - 1, 0))
    path = tmp_path / "schedule.yaml"
    path.write_text("lr_schedule: cosine\nlr_min: 0.0005\n")
    cfg = config(monkeypatch, "--cfg", str(path))
    assert base.resolve_round_lr(cfg, 500) == pytest.approx(.0005)
    cfg = config(monkeypatch, "--cfg", str(path), "--lr_min", "0.00005")
    rates = [base.resolve_round_lr(cfg, t) for t in range(501)]
    assert rates[::250] == pytest.approx([.005, .002525, .00005])
    assert all(a > b for a, b in zip(rates, rates[1:]))


@pytest.mark.parametrize("floor", ["-0.001", "0.006", "nan"])
def test_invalid_floor(monkeypatch, floor):
    with pytest.raises(ValueError, match="lr_min"):
        config(monkeypatch, "--lr_schedule", "cosine", "--lr_min", floor)


@pytest.mark.parametrize("entry", [expert_fedavg, expert_craft, expert_manifold])
def test_round_lr_log(monkeypatch, tmp_path, entry):
    def synthetic_data(cfg):
        cfg.vocab_size = 32
        cfg.sample_weights = [.5, .5]
        data = torch.utils.data.TensorDataset(torch.randint(1, 32, (4, 6)), torch.arange(4) % 2)
        data.labels = data.tensors[1].tolist()
        return {"train": data, "server_test": data, "split_dict": {"train": {0: [0, 1], 1: [2, 3]}}}

    monkeypatch.setattr(base, "init_dataset", synthetic_data)
    monkeypatch.setattr(base, "select_device", lambda cfg: setattr(cfg, "device", "cpu"))
    monkeypatch.setattr(sys, "argv", ["entry", "--dataset", "sst2", "--optimizer", "sgd",
        "--dim", "8", "--m", "2", "--frac", "2", "--T", "2", "--lr", "0.005",
        "--lr_schedule", "cosine", "--lr_min", "0.0005", "--output_dir", str(tmp_path),
        "--run_name", "trial", "--shared_server_lr", "1.0",
        "--server_lr", "1.0" if entry is expert_fedavg else "0.1"])
    entry.main()
    folder = tmp_path / "trial"
    with (folder / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((folder / "summary.json").read_text())
    for records in (rows, summary["round_results"]):
        assert [float(row["lr"]) for row in records] == pytest.approx([.005, .00275, .0005])
