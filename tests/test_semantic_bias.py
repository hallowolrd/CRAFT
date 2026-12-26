import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
from expert_semantic_bias import ALGORITHM_NAME, build_aggregator


def setup_server(tmp_path, dataset, **opts):
    cfg = base.load_cfg(Namespace(dataset=dataset, dim=16, m=2, frac=2, bs=2,
                                  output_dir=str(tmp_path), **opts), ALGORITHM_NAME)
    cfg.device = "cpu"
    cfg.vocab_size = 32
    cfg.sample_weights = [.25, .75]
    return base.Server(cfg, build_aggregator)


@pytest.mark.parametrize("dataset", list(base.DATASETS))
def test_local_round(tmp_path, dataset):
    torch.manual_seed(77)
    server = setup_server(tmp_path, dataset)
    cfg = server.cfg
    assert cfg.server_lr == cfg.shared_server_lr == 1.
    if cfg.dataset in base.TEXT_LENGTHS:
        x = torch.tensor([[1, 2, 0], [1, 2, 3], [3, 4, 5], [4, 1, 0]])
        if dataset == "obqa":
            x = x[:, None, :].repeat(1, 4, 1)
    else:
        x = torch.randn(4, 3, 32, 32)
    data = {"train": list(zip(x, torch.arange(4) % 2)), "split_dict": {0: [0], 1: [1, 2, 3]}}
    clients = base.Clients(cfg, data)
    clients.local_policy = server.algorithm.local_policy
    uploads = clients.local_update(server.model, [0, 1], 0)
    masses = list(uploads["class_mass"][0].values())
    assert all(m[:, 1:].sum() == 0 for m in masses)
    if server.algorithm.cls_pool:
        # Top-1 retains the raw gate and only CLS contributes in the last block.
        assert (masses[-1] > 0).sum() == 1
        assert 0 < masses[-1].sum().item() <= 1
        assert 65 / cfg.num_experts <= masses[0].sum().item() <= 65
    else:
        assert 0 < masses[-1].sum() <= (8 if dataset == "obqa" else 2)
    mean = {k: (v + uploads["models"][1][k]) / 2 for k, v in uploads["models"][0].items()}
    server.aggregate(uploads)
    for k, v in server.state.items():
        torch.testing.assert_close(v, mean[k])


def test_correction_and_next_broadcast(tmp_path):
    server = setup_server(tmp_path, "cifar10")
    cfg = server.cfg
    alg = server.algorithm
    group = next(iter(alg.groups))
    name, i = group
    key = alg.groups[group][0]
    shared = "head.bias"
    for t in range(11):
        before = server.state[key].clone()
        old = alg.momentum[key].clone()
        alg.prepare_round(server.model)
        torch.testing.assert_close(server.state[key], before + .85 * old)
        models, mass = {}, {}
        for j in [0, 1]:
            models[j] = {k: v.clone() for k, v in server.state.items()}
            models[j][key].add_(.01 * (1 + 2 * j))
            models[j][shared].add_(.01 * (1 + 2 * j))
            mass[j] = {n: torch.zeros(cfg.num_experts, 10) for n, _ in alg.groups}
            mass[j][name][i, j if t < 10 else 1] = 1
        anchor = server.state[key].clone()
        shared_anchor = server.state[shared].clone()
        server.aggregate(dict(models=models, selected_clients=[0, 1], class_mass=mass))
        step = server.state[key] - anchor
        assert step.mean().item() == pytest.approx(.02 if t < 10 else .01002, abs=2e-6)
        torch.testing.assert_close(alg.momentum[key], .85 * old + step)
        torch.testing.assert_close(server.state[shared], shared_anchor + .02)


def test_entry_and_prox(tmp_path, monkeypatch):
    import copy
    import expert_semantic_bias as module

    server = setup_server(tmp_path, "cifar10")
    local = copy.deepcopy(server.model)
    with torch.no_grad():
        local.head.bias[0].add_(2)
    loss = server.algorithm.penalty(local, server.model)
    assert loss.item() == pytest.approx(.004)
    loss.backward()
    assert local.head.bias.grad[0].item() == pytest.approx(.004)
    assert server.model.head.bias.grad is None

    samples = torch.utils.data.TensorDataset(torch.randn(4, 3, 32, 32), torch.arange(4))
    samples.labels = torch.arange(4)
    monkeypatch.setattr(base, "init_dataset", lambda cfg: {
        "train": samples, "server_test": samples, "split_dict": {"train": {0: [0], 1: [1, 2, 3]}}})
    monkeypatch.setattr(sys, "argv", ["expert_semantic_bias.py", "--dataset", "cifar10",
                                    "--T", "1", "--dim", "16", "--m", "2", "--frac", "2",
                                    "--output_dir", str(tmp_path), "--run_name", "smoke"])
    monkeypatch.setattr(base, "select_device", lambda cfg: setattr(cfg, "device", "cpu"))
    assert base.main(module.ALGORITHM_NAME, build_aggregator) == 0
    assert (tmp_path / "smoke" / "summary.json").exists()
