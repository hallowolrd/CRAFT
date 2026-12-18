"""CPU regression tests for shared steps, expert grouping and history."""
import argparse
import copy
from types import SimpleNamespace

import torch

import base
from expert_act_fedavg import ExpertActFedAvg
from expert_craft import ExpertCRAFT
from fedavg import FedAvg


def config(name, unified=False, override=None):
    suffix = "unified" if unified else "official"
    args = argparse.Namespace(cfg=f"cfgs/cifar10_switch_vit_{suffix}.yaml",
                              shared_server_lr=override)
    return base.load_cfg(args, algorithm_name=name)


def test_expert_framework():
    torch.set_num_threads(1)
    torch.manual_seed(77)
    old = config("fedavg")
    new = config("fedavg", True)
    assert {k for k in old if old[k] != new[k]} == {"cfg", "shared_step_policy"}
    assert config("fedavg", override=0.7).shared_step_policy == "unified"
    old.update(dict(dim=24, num_heads=4, num_classes=10, m=3, device="cpu",
                    sample_weights=[0.2, 0.5, 0.3]))
    initial = base.build_switch_vit(old)
    state = initial.state_dict()
    ids = [2, 0, 1]
    counts = {i: {b: [0, i+1, 1, 1] for b in (1, 3, 5)} for i in ids}
    models = {i: {k: v + torch.randn_like(v) * 0.01 for k, v in state.items()} for i in ids}
    uploads = dict(models=models, selected_clients=ids, expert_token_counts=counts)
    expected = {lr: base.sample_weighted_fedavg_state(
        state, models, ids, old.sample_weights, lr) for lr in (0.1, 1.0)}

    def make(cls, policy):
        cfg = copy.deepcopy(old)
        cfg.shared_step_policy = policy
        model = copy.deepcopy(initial)
        return cls(cfg, model), SimpleNamespace(model=model, state=model.state_dict(), cfg=cfg)

    for cls in (FedAvg, ExpertActFedAvg, ExpertCRAFT):
        for policy in ("legacy", "unified"):
            alg, server = make(cls, policy)
            alg.aggregate(server, uploads)
            shared = 1.0 if policy == "unified" or cls is ExpertCRAFT else 0.1
            assert alg.shared_step_size == shared and alg.expert_step_size == 0.1
            for key, value in server.state.items():
                if not base.EXPERT_PARAM_PATTERN.match(key):
                    assert torch.equal(value, expected[shared][key]), key
                elif cls is FedAvg or (cls is ExpertActFedAvg and ".experts.0." in key):
                    assert torch.equal(value, expected[0.1][key]), key
                elif cls is ExpertActFedAvg and ".experts.1." in key:
                    delta = torch.zeros_like(value)
                    for i in ids:
                        delta.add_(models[i][key] - state[key], alpha=(i+1)/6)
                    assert torch.equal(value, state[key] + 0.1 * delta), key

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
    print("PASS: legacy and unified steps, activation fallback, per-group history")
