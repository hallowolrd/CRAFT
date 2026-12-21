"""CPU regression tests for shared steps, expert grouping and history."""
import argparse
import copy
from types import SimpleNamespace

import torch

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))

import base
from expert_craft import ExpertCRAFT
from expert_fedavg import ExpertFedAvg
from expert_joint_craft import ExpertJointCRAFT


def config(name, override=1.0):
    args = argparse.Namespace(shared_server_lr=override)
    return base.load_cfg(args, algorithm_name=name)


def test_expert_framework():
    torch.set_num_threads(1)
    torch.manual_seed(77)
    settings = config("expert_fedavg")
    assert settings.shared_step_policy == "unified"
    assert config("expert_fedavg", override=0.7).shared_server_lr == 0.7
    settings.update(dict(dim=24, num_heads=4, num_classes=10, m=3, device="cpu",
                    sample_weights=[0.2, 0.5, 0.3]))
    initial = base.build_switch_vit(settings)
    state = initial.state_dict()
    ids = [2, 0, 1]
    models = {i: {k: v + torch.randn_like(v) * 0.01 for k, v in state.items()} for i in ids}
    uploads = dict(models=models, selected_clients=ids)
    expected = {lr: base.sample_weighted_fedavg_state(
        state, models, ids, settings.sample_weights, lr) for lr in (0.1, 1.0)}

    def make(cls, policy):
        cfg = copy.deepcopy(settings)
        cfg.shared_step_policy = policy
        model = copy.deepcopy(initial)
        return cls(cfg, model), SimpleNamespace(model=model, state=model.state_dict(), cfg=cfg)

    for cls in (ExpertFedAvg, ExpertCRAFT, ExpertJointCRAFT):
        for policy in ("legacy", "unified"):
            alg, server = make(cls, policy)
            alg.aggregate(server, uploads)
            shared = 1.0 if policy == "unified" or cls in (ExpertCRAFT, ExpertJointCRAFT) else 0.1
            assert alg.shared_step_size == shared and alg.expert_step_size == 0.1
            for key, value in server.state.items():
                if not base.EXPERT_PARAM_PATTERN.match(key):
                    assert torch.equal(value, expected[shared][key]), key
                elif cls is ExpertFedAvg:
                    assert torch.equal(value, expected[0.1][key]), key

    settings.log_expert_dispatch = False
    assert not base.needs_activation_counts(settings)
    settings.expert_rho_mode = "activation_count"
    assert base.needs_activation_counts(settings)
    settings.expert_rho_mode = "sample_count"
    settings.algorithm_needs_activation_counts = True
    assert base.needs_activation_counts(settings)

    class Probe(base.ExpertAggregator):
        def aggregate_expert(self, ctx):
            assert ctx.round_id in (0, 1)
            assert ctx.client_ids == tuple(uploads["selected_clients"])
            assert ctx.previous_client_ids == (tuple(ids) if ctx.round_id else ())
            assert (ctx.previous_update is None) == (ctx.round_id == 0)
            if ctx.round_id:
                assert torch.all(ctx.previous_update == ctx.expert_id + 1)
            return torch.full_like(ctx.client_updates[0], ctx.expert_id + 1)

    probe, server = make(Probe, "unified")
    probe.aggregate(server, uploads)
    uploads["selected_clients"] = ids[::-1]
    probe.aggregate(server, uploads)
    assert len(probe.previous_expert_updates) == 24 and probe.round_id == 2


if __name__ == "__main__":
    test_expert_framework()
    print("PASS: legacy and unified steps, activation count selection, per-group history")


def test_readme_training_commands(monkeypatch):
    """Check the documented settings without downloading data or starting training."""
    import importlib
    import shlex

    monkeypatch.chdir(ROOT)
    runs = []
    monkeypatch.setattr(base, "run_experiment", lambda cfg, builder: runs.append(cfg))
    for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("python -u algorithms/"):
            argv = shlex.split(line)[2:]
            monkeypatch.setattr(sys, "argv", argv)
            importlib.import_module(Path(argv[0]).stem).main()
    assert {cfg.alg for cfg in runs} == {"expert_manifold", "expert_craft", "expert_fedavg", "expert_joint_craft"}
    assert {cfg.dataset for cfg in runs} == set(base.DATASETS)
    for cfg in runs:
        assert cfg.dim == 128
        assert (cfg.seed, cfg.T) == (77, 500)
        assert (cfg.m, cfg.frac) == ((100, 10) if cfg.dataset.startswith("sst") else (200, 20))
        assert (cfg.server_lr, cfg.shared_server_lr, cfg.shared_step_policy) == (0.1, 1., "unified")
        assert cfg.expert_rho_mode == "sample_count"
    cfg = next(c for c in runs if c.alg == "expert_manifold")
    assert (cfg.manifold_mode, cfg.history_window, cfg.memory_decay, cfg.max_angle) == (
        "R5-C", 10, .9, .35)


def test_switch_vit_default_and_legacy_width(monkeypatch):
    for flags, width in [([], 128), (["--dim", "256"], 256)]:
        monkeypatch.setattr(sys, "argv", ["expert_craft.py", *flags])
        cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_craft")
        cfg.num_classes = 10
        model = base.build_switch_vit(cfg)
        assert cfg.dim == width
        assert model.patch_embed.out_channels == width
        assert len(model.moe_layers()) == 3
        for moe in model.moe_layers():
            assert len(moe.experts) == 4 and moe.top_k == 2
            assert moe.experts[0].fc1.out_features == 4 * width
        assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
