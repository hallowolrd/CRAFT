import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
from expert_e2 import ExpertE2
from expert_e3 import ExpertE3
from expert_e4 import ExpertE4
from expert_manifold import ExpertManifold


def test_route_mass_uses_raw_selected_probabilities():
    layer = base.MoEFFN(4, 8)
    layer.route_mass = torch.zeros(4)
    x = torch.randn(2, 5, 4)
    probs = layer.router(x).softmax(-1)
    values, ids = probs.topk(2)
    expected = torch.zeros_like(probs).scatter(-1, ids, values).sum((0, 1))
    layer(x)
    layer(x)
    torch.testing.assert_close(layer.route_mass, 2 * expected)
    assert not layer.route_mass.requires_grad


@pytest.mark.parametrize("builder,groups", [(ExpertManifold, 24), (ExpertE2, 24), (ExpertE3, 12), (ExpertE4, 12)])
@pytest.mark.parametrize("text", [False, True])
def test_route_aggregation(builder, groups, text):
    torch.manual_seed(77)
    cfg = SimpleNamespace(dataset="agnews" if text else "cifar10", dim=8, num_heads=2, depth=6, moe_layers=[1, 3, 5],
                          num_experts=4, top_k=2, mlp_ratio=2, num_classes=2,
                          vocab_size=20, max_length=8, input_size=8, device="cpu",
                          seed=77, m=4, sample_weights=[.25]*4, E=1, bs=2,
                          lr=.005, lr_decay=.999, history_window=1, shared_server_lr=1.)
    model = base.SwitchTransformer(cfg) if text else base.SwitchViT(cfg)
    model.loss = torch.nn.CrossEntropyLoss()
    server = SimpleNamespace(model=model, state=model.state_dict(), cfg=cfg)
    agg = builder(cfg, model)
    assert len(agg.expert_group_ids) == groups
    if builder is ExpertE4:
        cfg.log_expert_dispatch = False
        cfg.algorithm_needs_activation_counts = agg.requires_activation_counts
    data = torch.randint(1, 20, (8, 8)) if text else torch.randn(8, 3, 8, 8)
    clients = base.Clients(cfg, {"train": list(zip(data, torch.arange(8) % 2)),
                                 "split_dict": {i: [2*i, 2*i+1] for i in range(4)}})
    for t, ids in enumerate(([0, 1], [2, 3], [0, 1])):
        uploads = clients.local_update(model, ids, t)
        avg = sum(uploads["models"][i]["head.weight"] for i in ids) / 2
        agg.aggregate(server, uploads)
        torch.testing.assert_close(model.head.weight, avg)
        assert len(agg.rows) == groups
        if builder is ExpertManifold:
            assert "expert_route_mass" not in uploads
            continue
        if builder is ExpertE4:
            assert "expert_route_mass" not in uploads
            stats = uploads["expert_token_counts"]
            for cid in ids:
                for counts in stats[cid].values():
                    assert sum(counts) == 2 * (8 if text else 5) * cfg.top_k
        else:
            stats = uploads["expert_route_mass"]
        for key, bank in agg.banks.items():
            block, expert = base.parse_expert_group_key(key)
            assert set(agg.route_history[key]) == set(bank.last)
            for cid in set(ids) & set(bank.last):
                assert agg.route_history[key][cid] == stats[cid][block][expert]
        if t:
            assert any(row["cached"] for row in agg.rows)


def test_history_mass_tracks_direction_and_decay():
    agg = ExpertE2.__new__(ExpertE2)
    agg.round_id, agg.window, agg.decay = 5, 3, .5
    agg.route_history = {"g": {0: 4., 1: 1., 2: 10., 3: 5.}}
    bank = SimpleNamespace(last={0: 3, 1: 4, 2: 5})
    ctx = SimpleNamespace(group_key="g", block_id=1, expert_id=0, route_mass={2: {1: [7.]}})
    mass = agg._history_mass(ctx, bank)
    assert mass == {0: 4., 1: 1., 2: 7.}
    ids, weights, _ = agg._absent(bank.last, [2], torch.empty(1), mass)
    assert ids == [0, 1]
    torch.testing.assert_close(weights, torch.tensor([2/3, 1/3]))


@pytest.mark.parametrize("builder", [ExpertE2, ExpertE3, ExpertE4])
def test_alignment_uses_active_route_mass(builder):
    cfg = SimpleNamespace(dim=8, num_classes=2, input_size=8, seed=77,
                          sample_weights=[.25] * 4)
    agg = builder(cfg, base.SwitchViT(cfg))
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
    if builder is ExpertE4:
        torch.testing.assert_close(update[:2], torch.tensor([.3, .7]))
        assert agg.route_history[ctx.group_key] == {2: 3, 3: 7}
        assert cfg.effective_expert_rho_mode == "activation_count"
        return
    torch.testing.assert_close(update[:2], torch.tensor([.9, .1]))
    assert cfg.effective_expert_rho_mode == "route_mass"
    for blocks in ctx.route_mass.values():
        blocks[1][1] = 0.
    update = agg.aggregate_expert(ctx)
    torch.testing.assert_close(update[:2], torch.tensor([.5, .5]))
