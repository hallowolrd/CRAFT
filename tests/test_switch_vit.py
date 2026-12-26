"""Offline checks for the SwitchViT image encoder."""
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
import expert_craft
import expert_fedavg
import expert_joint_craft
import expert_manifold
import expert_semantic_bias


@pytest.mark.parametrize("dataset", ["cifar10", "cifar100", "cinic10"])
def test_image_selection(dataset):
    cfg = base.load_cfg(Namespace(dataset=dataset), "expert_e7")
    assert (cfg.model, cfg.num_experts, cfg.top_k, cfg.aux_loss_coef) == ("switch_vit", 8, 1, 0)
    model = base.SwitchViT(cfg).eval()
    with torch.no_grad():
        model(torch.randn(1, 3, 32, 32))
    assert len(model.moe_layers()) == 3
    assert all(len(layer.experts) == 8 and layer.last_dispatch_count == 65
               for layer in model.moe_layers())


@pytest.mark.parametrize("entry", [expert_fedavg, expert_craft, expert_joint_craft,
                                   expert_manifold, expert_semantic_bias])
def test_image_round(entry, tmp_path):
    torch.manual_seed(77)
    cfg = base.load_cfg(Namespace(dataset="cifar10", model="switch_vit", dim=16,
                                  m=2, frac=2, bs=2, output_dir=str(tmp_path)), entry.ALGORITHM_NAME)
    cfg.device = "cpu"
    cfg.sample_weights = [.5, .5]
    builder = entry.ExpertManifold if entry is expert_manifold else entry.build_aggregator
    server = base.Server(cfg, builder)
    assert isinstance(server.model, base.SwitchViT)
    data = {"train": list(zip(torch.randn(4, 3, 32, 32), torch.arange(4) % 2)),
            "split_dict": {0: [0, 1], 1: [2, 3]}}
    clients = base.Clients(cfg, data)
    clients.local_policy = getattr(server.algorithm, "local_policy", None)
    uploads = clients.local_update(server.model, [0, 1], 0)
    assert base._aggregate_train_metrics(uploads["client_train_metrics"])["avg_train_aux_loss"] == 0
    if entry is expert_manifold:
        assert len(server.algorithm.expert_group_ids) == 48
        assert sum(uploads["expert_route_mass"][0][5]) > 0
    if entry is expert_semantic_bias:
        assert not server.algorithm.text and server.algorithm.cls_pool
        masses = list(uploads["class_mass"][0].values())
        assert masses[0].sum() > 2 and 0 < masses[-1].sum() <= 2
    server.aggregate(uploads)
    assert all(torch.isfinite(p).all() for p in server.model.parameters())
