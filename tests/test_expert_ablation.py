import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
import expert_ablation as ab
from expert_manifold import DirectionBank, Sphere


@pytest.mark.parametrize("variant", ab.VARIANTS)
@pytest.mark.parametrize("text", [False, True])
def test_round_trip(variant, text, tmp_path):
    torch.manual_seed(77)
    cfg = SimpleNamespace(ablation=variant, drift_beta=1., dim=8, depth=6, num_heads=2,
                          moe_layers=[1, 3, 5], mlp_ratio=2, top_k=2, num_experts=4,
                          dataset="agnews" if text else "cifar10", num_classes=2,
                          input_size=8, vocab_size=20, max_length=8, sample_weights=[.25]*4,
                          seed=77, m=4, E=1, bs=2, lr=.005, lr_decay=.999, device="cpu",
                          shared_server_lr=1., dir_res=str(tmp_path), log_expert_dispatch=False)
    model = base.SwitchTransformer(cfg) if text else base.SwitchViT(cfg)
    model.loss = torch.nn.CrossEntropyLoss()
    server = SimpleNamespace(model=model, state=model.state_dict(), cfg=cfg)
    agg = ab.ExpertAblation(cfg, model)
    cfg.algorithm_needs_activation_counts = agg.requires_activation_counts
    x = torch.randint(1, 20, (8, 8)) if text else torch.randn(8, 3, 8, 8)
    if text:
        x[::2, 3:] = 0
    clients = base.Clients(cfg, {"train": list(zip(x, torch.arange(8) % 2)),
                                 "split_dict": {i: [2*i, 2*i+1] for i in range(4)}})
    for t, ids in enumerate(([0, 1], [2, 3], [0, 2])):
        uploads = clients.local_update(model, ids, t)
        if variant == "e5":
            assert "expert_token_counts" in uploads and "expert_route_mass" not in uploads
        if variant == "e6":
            assert 0 < sum(uploads["expert_route_mass"][ids[0]][5]) <= 2
        if variant == "e7":
            assert sum(uploads["expert_route_mass"][ids[0]][5]) > 0
        if variant in ab.DRIFT:
            pairs = uploads["expert_pairs"][ids[0]][5]
            assert pairs.sum() == 2 * (11 if text else 10)
        avg = sum(uploads["models"][i]["head.weight"] for i in ids) / 2
        agg.aggregate(server, uploads)
        torch.testing.assert_close(model.head.weight, avg)
        assert len(agg.rows) == 24 and all(r["mode"] == variant.upper() for r in agg.rows)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        if variant in ab.BANK_REFERENCE:
            assert not agg.previous_expert_updates
        if variant in {"b0", "e10"}:
            assert all(r["step_distance"] == 0 for r in agg.rows)
        elif t == 1 and variant != "e9":
            assert any(r["cached"] for r in agg.rows)


@pytest.mark.parametrize("variant", ab.VARIANTS)
def test_cli(variant, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ablation", "--variant", variant.upper(), "--dataset",
                                      "cifar10", "--shared_server_lr", "1.0"])
    def capture(cfg, builder):
        assert cfg.alg == "expert_" + variant
        cfg.sample_weights = [1 / cfg.m] * cfg.m
        agg = builder(cfg, base.SwitchViT(cfg))
        assert agg.variant == variant
        assert agg.decay == (1. if variant in {"e11", "e12"} else .9)
        assert agg.cap == (0. if variant in {"b0", "e10"} else .35)
    monkeypatch.setattr(base, "run_experiment", capture)
    ab.main()


def test_gradient_statistic():
    layer = base.MoEFFN(4, 8)
    layer.route_mode, layer.route_batch_size, layer.route_mass = "gradient", 2, torch.zeros(4)
    x = torch.randn(2, 5, 4)
    values, ids = layer.router(x).softmax(-1).topk(2)
    layer(x)[:, 0].sum().backward()
    expected = torch.zeros(4).scatter_add_(0, ids[:, 0].flatten(), values[:, 0].flatten() * 4)
    torch.testing.assert_close(layer.route_mass, expected)


@pytest.mark.parametrize("variant", ["e8", "e9", "e10"])
def test_reference(variant):
    agg = ab.ExpertAblation.__new__(ab.ExpertAblation)
    agg.variant, agg.round_id, agg.window, agg.decay = variant, 2, 10, .9
    bank = DirectionBank(10)
    agg.banks, agg.route_history = {"k": bank}, {"k": {0: 1., 1: 1.}}
    U = torch.eye(4)[:2]
    bank.record(1, [0, 1, 2], [1]*3, torch.tensor([[-.6, 0, .8, 0], [0, 0, 0, 1.], [1., 0, 0, 0]]))
    sphere = agg._make_sphere("k", U, torch.tensor([.5, .5]), [2], torch.ones(4))
    expected = torch.tensor([.8, 0.]) if variant == "e9" else torch.tensor([.8, 1.]) / math.sqrt(2)
    torch.testing.assert_close(sphere.d[2:], expected, atol=.001, rtol=0)


def test_matched_steps():
    sphere = Sphere(torch.eye(4)[:2], torch.tensor([.5, .5]), torch.tensor([0., 0., 1., 0.]))
    history = torch.tensor([[-.8, 0., 0., .6]])
    agg = ab.ExpertAblation.__new__(ab.ExpertAblation)
    agg.cap = .35
    for v in ("b1", "b2"):
        agg.variant = v
        row = {}
        d, _, status, _, _ = agg._step(sphere, history, torch.ones(1), row)
        assert status == "matched"
        assert float((d - sphere.d).norm()) == pytest.approx(2 * math.sin(.35/2))
        assert (sphere.errors(d)[0] < 1e-6) == (v == "b2")


def test_drift_does_not_compound():
    a, b = torch.eye(2, dtype=torch.long)
    assert ab.jsd(a, b) == pytest.approx(math.log(2))
    assert ab.jsd(a, a) == ab.jsd(a, b * 0) == 0.
    agg = ab.ExpertAblation.__new__(ab.ExpertAblation)
    agg.variant, agg.round_id, agg.beta, agg.drift = "e12", 2, 1., {}
    agg.pairs = {1: {0: [a]}, 2: {0: [b]}}
    agg.route_history = {"k": {0: 4.}}
    for _ in range(2):
        result = agg._history_mass(SimpleNamespace(group_key="k", block_id=0, expert_id=0),
                                   SimpleNamespace(last={0: 1}))
        assert result[0] == pytest.approx(2.)
        assert agg.route_history["k"][0] == 4.
