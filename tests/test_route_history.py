import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
from expert_manifold import ExpertManifold, main


def test_gradient_statistic():
    layer = base.MoEFFN(4, 8)
    layer.route_mode, layer.route_batch_size, layer.route_mass = "gradient", 2, torch.zeros(4)
    x = torch.randn(2, 5, 4)
    values, ids = layer.router(x).softmax(-1).topk(2)
    layer(x)[:, 0].sum().backward()
    expected = torch.zeros(4).scatter_add_(0, ids[:, 0].flatten(), values[:, 0].flatten() * 4)
    torch.testing.assert_close(layer.route_mass, expected)


@pytest.mark.parametrize("text", [False, True])
def test_route_aggregation(text, tmp_path):
    torch.manual_seed(77)
    cfg = SimpleNamespace(dataset="agnews" if text else "cifar10", dim=8, num_heads=2, depth=6, moe_layers=[1, 3, 5],
                          num_experts=4, top_k=2, mlp_ratio=2, num_classes=2,
                          vocab_size=20, max_length=8, input_size=8, device="cpu",
                          seed=77, m=4, sample_weights=[.25]*4, E=1, bs=2,
                          lr=.005, lr_decay=.999, history_window=1, shared_server_lr=1.)
    if text:
        cfg.num_experts, cfg.top_k, cfg.embedding_dim = 8, 1, cfg.dim
        cfg.dropout, cfg.attention_dropout, cfg.aux_loss_coef = .1, .1, .01
    model = base.SwitchSmall8(cfg) if text else base.SwitchViT(cfg)
    groups = 48 if text else 24
    model.loss = torch.nn.CrossEntropyLoss()
    server = SimpleNamespace(model=model, state=model.state_dict(), cfg=cfg)
    agg = ExpertManifold(cfg, model)
    assert len(agg.expert_group_ids) == groups
    cfg.dir_res = str(tmp_path)
    cfg.log_expert_dispatch = False
    data = torch.randint(1, 20, (8, 8)) if text else torch.randn(8, 3, 8, 8)
    clients = base.Clients(cfg, {"train": list(zip(data, torch.arange(8) % 2)),
                                 "split_dict": {i: [2*i, 2*i+1] for i in range(4)}})
    for t, ids in enumerate(([0, 1], [2, 3], [0, 1])):
        uploads = clients.local_update(model, ids, t)
        avg = sum(uploads["models"][i]["head.weight"] for i in ids) / 2
        agg.aggregate(server, uploads)
        torch.testing.assert_close(model.head.weight, avg)
        assert len(agg.rows) == groups and all(r["mode"] == "E7" for r in agg.rows)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        stats = uploads["expert_route_mass"]
        assert sum(stats[ids[0]][5]) > 0
        for key, bank in agg.banks.items():
            block, expert = base.parse_expert_group_key(key)
            assert set(agg.route_history[key]) == set(bank.last)
            for cid in (i for i in ids if bank.last.get(i) == t):
                assert agg.route_history[key][cid] == stats[cid][block][expert]
        if t:
            assert any(row["cached"] for row in agg.rows)


def test_history_mass_tracks_direction_and_decay():
    agg = ExpertManifold.__new__(ExpertManifold)
    agg.round_id, agg.window, agg.decay = 5, 3, .5
    agg.route_history = {"g": {0: 4., 1: 1., 2: 10., 3: 5.}}
    bank = SimpleNamespace(last={0: 3, 1: 4, 2: 5})
    ctx = SimpleNamespace(group_key="g", block_id=1, expert_id=0, route_mass={2: {1: [7.]}})
    mass = agg._history_mass(ctx, bank)
    assert mass == {0: 4., 1: 1., 2: 7.}
    ids, weights, _ = agg._absent(bank.last, [2], torch.empty(1), mass)
    assert ids == [0, 1]
    torch.testing.assert_close(weights, torch.tensor([2/3, 1/3]))


def test_alignment_uses_active_gradient_mass():
    cfg = SimpleNamespace(dim=8, num_classes=2, input_size=8, seed=77,
                          sample_weights=[.25] * 4)
    agg = ExpertManifold(cfg, base.SwitchViT(cfg))
    agg.rows = []
    ctx = base.ExpertContext(
        round_id=0, group_key="blocks.1.ffn.experts.1.fc1",
        block_id=1, expert_id=1, fc_name="fc1", client_ids=(2, 0, 3),
        previous_client_ids=(), client_updates=torch.tensor([[1., 0., 0.],
                                                            [0., 0., 0.],
                                                            [0., 2., 0.]]),
        weights=torch.ones(3) / 3, normalize_weights=True,
        previous_update=None, token_counts={2: {1: [1, 3]}, 0: {1: [1, 100]}, 3: {1: [1, 7]}},
        route_mass={2: {1: [1., 9.]}, 0: {1: [1., 100.]}, 3: {1: [1., 1.]}},
    )
    update = agg.aggregate_expert(ctx)
    torch.testing.assert_close(update[:2], torch.tensor([.9, .1]))
    assert cfg.effective_expert_rho_mode == "gradient_route_mass"
    for blocks in ctx.route_mass.values():
        blocks[1][1] = 0.
    update = agg.aggregate_expert(ctx)
    torch.testing.assert_close(update[:2], torch.tensor([.5, .5]))

    # A selected client with zero update is still excluded from history.
    agg.round_id = 1
    ids, _, _ = agg._absent({0: 0, 1: 0}, ctx.client_ids, update, {0: 2., 1: 1.})
    assert ids == [1]


def test_e7_entry(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["expert_manifold.py", "--dataset", "cifar10"])

    def capture(cfg, builder):
        assert cfg.alg == "expert_e7"
        cfg.sample_weights = [1 / cfg.m] * cfg.m
        agg = builder(cfg, base.SwitchViT(cfg))
        assert cfg.ablation == "e7" and cfg.route_mode == "gradient"
        assert cfg.collect_route_mass and not cfg.collect_route_pairs
        assert (agg.window, agg.decay, agg.cap) == (10, .9, .35)
        assert (agg.expert_step_size, agg.shared_step_size) == (.1, 1.)

    monkeypatch.setattr(base, "run_experiment", capture)
    main()
