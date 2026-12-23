import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
import expert_energy as ab
from expert_manifold import Sphere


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
    agg = ab.Energy(cfg, model)
    cfg.algorithm_needs_activation_counts = agg.requires_activation_counts
    x = torch.randint(1, 20, (8, 8)) if text else torch.randn(8, 3, 8, 8)
    if text:
        x[::2, 3:] = 0
    clients = (ab.DualClients if variant in ab.MIXED else base.Clients)(cfg, {"train": list(zip(x, torch.arange(8) % 2)),
                                 "split_dict": {i: [2*i, 2*i+1] for i in range(4)}})
    for t, ids in enumerate(([0, 1], [2, 3], [0, 2])):
        uploads = clients.local_update(model, ids, t)
        avg = sum(uploads["models"][i]["head.weight"] for i in ids) / 2
        agg.aggregate(server, uploads)
        torch.testing.assert_close(model.head.weight, avg)
        assert len(agg.rows) == 24 and all(r["mode"] == variant.upper() for r in agg.rows)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        if variant in ab.MIXED:
            assert all(not m.router._forward_hooks for m in model.moe_layers())
            stats = uploads["raw_gate_mass" if variant == "e16" else "expert_route_mass"]
            for key, bank in agg.banks.items():
                b, e = base.parse_expert_group_key(key)
                for cid in (i for i in ids if bank.last.get(i) == t):
                    assert agg.route_history[key][cid] == stats[cid][b][e]
        if variant == "e14":
            assert all(r["step_distance"] == 0 for r in agg.rows)
        if variant in ab.JOINT:
            for groups in agg.groups_by_fc.values():
                rows = [r for r in agg.rows if r["group"] in {g["key"] for g in groups}]
                assert len(rows) == 4
                assert sum(r["norm"]**2 for r in rows) == pytest.approx(
                    sum(r["original_norm"]**2 for r in rows), rel=1.1e-5)
                assert all(r["original_projection_drift"] <= 1e-5 for r in rows)
                assert all(r["joint_after"] <= r["joint_before"] for r in rows if r["joint_after"] is not None)
        if t == 1 and variant != "e14":
            assert any(r["step_distance"] > 0 for r in agg.rows)


@pytest.mark.parametrize("variant", ab.VARIANTS)
def test_entry(variant, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["energy", "--variant", variant.upper(),
                                     "--dataset", "cifar10", "--shared_server_lr", "1.0"])
    monkeypatch.setattr(base, "select_device", lambda cfg: setattr(cfg, "device", "cpu"))
    monkeypatch.setattr(base, "init_dataset", lambda cfg: {})
    def check(cfg, builder):
        assert cfg.alg == "expert_" + variant
        cfg.sample_weights = [1/cfg.m] * cfg.m
        alg = builder(cfg, base.SwitchViT(cfg))
        assert alg.expert_step_size == (.1047 if variant == "e7_lr" else .1)
        assert alg.shared_step_size == 1.
        return alg
    monkeypatch.setattr(base, "Server", check)
    monkeypatch.setattr(base, "FL_train", lambda *args: None)
    ab.main()


def test_dual_statistics_and_baseline_equivalence():
    from expert_ablation import ExpertAblation
    torch.manual_seed(5)
    cfg = SimpleNamespace(ablation="e7", dim=8, num_heads=2, num_classes=2,
                          dataset="cifar10", input_size=8, sample_weights=[.25]*4,
                          seed=77, m=4, E=1, bs=2, lr=.005, lr_decay=.999, device="cpu",
                          shared_server_lr=1., log_expert_dispatch=False)
    model = base.SwitchViT(cfg)
    model.loss = torch.nn.CrossEntropyLoss()
    data = {"train": list(zip(torch.randn(12, 3, 8, 8), torch.arange(12) % 2)),
            "split_dict": {i: list(range(3*i, 3*i+3)) for i in range(4)}}
    other = copy.deepcopy(model)
    cfg2 = copy.deepcopy(cfg)
    cfg2.ablation, cfg2.radius_beta = "e18", 0.
    a, b = ExpertAblation(cfg, model), ab.Energy(cfg2, other)
    servers = [SimpleNamespace(model=m, state=m.state_dict(), cfg=c)
               for m, c in [(model, cfg), (other, cfg2)]]
    for t, ids in enumerate(([0, 1], [2, 3], [0, 2], [1, 3], [0, 1])):
        torch.manual_seed(77+t)
        ref = base.Clients(cfg, data).local_update(model, ids, t)
        torch.manual_seed(77+t)
        dual = ab.DualClients(cfg2, data).local_update(other, ids, t)
        torch.manual_seed(77+t)
        raw = base.Clients(SimpleNamespace(**{**vars(cfg), "route_mode":"all"}), data).local_update(model, ids, t)
        assert dual["raw_gate_mass"] == raw["expert_route_mass"]
        assert dual["expert_route_mass"] == ref["expert_route_mass"]
        for i in ids:
            for key, value in ref["models"][i].items():
                assert torch.equal(value, dual["models"][i][key])
        a.aggregate(servers[0], ref)
        b.aggregate(servers[1], dual)
        for k, value in model.state_dict().items():
            assert torch.equal(value, other.state_dict()[k])


@pytest.mark.parametrize("weighted", [False, True])
def test_redistribution(weighted):
    parts = []
    for mass, h in [(1., [-.8, 0., -.6]), (3., [-.8, 0., .6])]:
        sphere = Sphere(torch.eye(3)[:2], torch.tensor([.5, .5]), torch.tensor([0., 0., 1.]))
        parts.append(ab.Part(sphere, sphere.d, {}, torch.tensor([h]), torch.ones(1), mass))
    ab.joint_step(parts, weighted, .35)
    assert parts[0].row["joint_weight"] == (.25 if weighted else .5)
    assert parts[0].d.norm() < parts[0].sphere.d.norm()
    assert parts[1].d.norm() > parts[1].sphere.d.norm()
    assert parts[0].row["joint_energy_error"] < 1e-5


def test_radius_scaling_keeps_current_projection():
    alg = ab.Energy.__new__(ab.Energy)
    alg.variant, alg.beta = "e18", 1.
    alg.uploads = {"expert_route_mass": {0: {1: [3., 1.]}, 1: {1: [3., 1.]}}}
    U = torch.eye(3)[:2]
    rho = torch.tensor([.5, .5])
    s = alg._make_sphere("blocks.1.ffn.experts.0.fc1", U, rho, [0, 1],
                         torch.tensor([0., 0., 1.]))
    assert s.radius ** 2 == pytest.approx(1.5)
    torch.testing.assert_close(U @ s.d, rho)
