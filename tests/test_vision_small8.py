"""Offline checks for the opt-in Top-1 image encoder."""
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
def test_image_selection(monkeypatch, dataset):
    old = base.load_cfg(Namespace(dataset=dataset), "expert_e7")
    assert (old.model, old.num_experts, old.top_k, old.aux_loss_coef) == ("switch_vit", 8, 1, 0)
    original = base.SwitchViT(old).eval()
    with torch.no_grad():
        original(torch.randn(1, 3, 32, 32))
    assert len(original.moe_layers()) == 3
    assert all(len(layer.experts) == 8 and layer.last_dispatch_count == 65
               for layer in original.moe_layers())
    monkeypatch.setattr(sys, "argv", ["entry", "--model", "switch_vit_small8", "--dataset", dataset])
    cfg = base.load_cfg(base.args_parser("expert_e7"), "expert_e7")
    assert (cfg.dim, cfg.num_experts, cfg.top_k, cfg.aux_loss_coef) == (128, 8, 1, .01)
    torch.manual_seed(77)
    model = base.SwitchViTSmall8(cfg).eval()
    assert sum(p.numel() for p in model.parameters()) == 3944586 + (cfg.num_classes - 10) * 129
    layers = model.moe_layers()
    assert len(layers) == 3
    outputs = []

    def capture(module, inputs, output):
        output.retain_grad()
        outputs.append(output)

    layers[-1].register_forward_hook(capture)
    logits, aux = model(torch.randn(2, 3, 32, 32), return_aux=True)
    assert logits.shape == (2, cfg.num_classes) and aux.shape == (3,)
    assert all(len(l.experts) == 8 and l.last_dispatch_count == l.last_token_count == 128
               for l in layers)
    logits[:, 0].sum().backward()
    assert outputs[0].shape == (2, 64, 128)
    assert (outputs[0].grad.norm(dim=-1) > 0).all()


@pytest.mark.parametrize("entry", [expert_fedavg, expert_craft, expert_joint_craft,
                                   expert_manifold, expert_semantic_bias])
def test_image_round(entry, tmp_path):
    torch.manual_seed(77)
    cfg = base.load_cfg(Namespace(dataset="cifar10", model="switch_vit_small8", dim=16,
                                  m=2, frac=2, bs=2, output_dir=str(tmp_path)), entry.ALGORITHM_NAME)
    cfg.device = "cpu"
    cfg.sample_weights = [.5, .5]
    builder = entry.ExpertManifold if entry is expert_manifold else entry.build_aggregator
    server = base.Server(cfg, builder)
    assert isinstance(server.model, base.SwitchViTSmall8)
    data = {"train": list(zip(torch.randn(4, 3, 32, 32), torch.arange(4) % 2)),
            "split_dict": {0: [0, 1], 1: [2, 3]}}
    clients = base.Clients(cfg, data)
    clients.local_policy = getattr(server.algorithm, "local_policy", None)
    uploads = clients.local_update(server.model, [0, 1], 0)
    assert base._aggregate_train_metrics(uploads["client_train_metrics"])["avg_train_aux_loss"] > 0
    if entry is expert_manifold:
        assert len(server.algorithm.expert_group_ids) == 48
        assert sum(uploads["expert_route_mass"][0][5]) > 0
    if entry is expert_semantic_bias:
        assert not server.algorithm.text and not server.algorithm.cls_pool
        assert all(mass.sum() > 2 for mass in uploads["class_mass"][0].values())
    server.aggregate(uploads)
    assert all(torch.isfinite(p).all() for p in server.model.parameters())
