import copy
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from torch.nn.functional import cross_entropy, pad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
from expert_craft import ExpertCRAFT
from expert_fedavg import ExpertFedAvg
from expert_manifold import ExpertManifold


def config(dataset="sst2", alg="expert_e7", **kwargs):
    cfg = base.load_cfg(Namespace(dataset=dataset, **kwargs), algorithm_name=alg)
    cfg.device = "cpu"
    cfg.vocab_size = 32
    return cfg


@pytest.mark.parametrize("name", list(base.TEXT_LENGTHS))
def test_small8_forward(name):
    cfg = config(name, dim=16)
    assert (cfg.text_arch, cfg.top_k, cfg.num_experts, cfg.aux_loss_coef) == ("small8", 1, 8, .01)
    model = base.SwitchSmall8(cfg).eval()
    x = torch.tensor([[1, 5, 2, 0], [1, 7, 6, 2]])
    if name == "obqa":
        x = x[:, None, :].repeat(1, 4, 1)
        x[:, :, 1] = torch.arange(4) + 3
    base.enable_dispatch_counting(model, True)
    pred, aux = model(x, return_aux=True)
    assert pred.shape == (2, cfg.num_classes)
    assert aux.shape == (3,)
    assert all(sum(row) == x.ne(0).sum() for row in base.collect_layer_token_counts(model).values())
    extended, other = model(pad(x, (0, 5)), return_aux=True)
    torch.testing.assert_close(pred, extended)
    torch.testing.assert_close(aux, other)
    if name == "obqa":
        torch.testing.assert_close(model(x.flip(1)), pred.flip(1))
    cross_entropy(pred, torch.tensor([0, 1])).backward()
    assert all(layer.router.weight.grad.norm() > 0 for layer in model.moe_layers())


def test_balance_gradient_isolation():
    torch.manual_seed(77)
    model = base.SwitchSmall8(config(dim=16)).eval()
    x, y = torch.randint(1, 25, (3, 9)), torch.tensor([1, 0, 1])
    task_only, joint = copy.deepcopy(model), copy.deepcopy(model)
    for net in (task_only, model):
        for layer in net.moe_layers():
            layer.route_mode = "gradient"
            layer.route_batch_size = len(y)
            layer.route_mass = torch.zeros(8)
    cross_entropy(task_only(x), y).backward()
    pred, aux = model(x, return_aux=True)
    base.backward_local(cross_entropy(pred, y), .01 * aux.mean(), model.moe_layers())
    pred, aux = joint(x, return_aux=True)
    (cross_entropy(pred, y) + .01 * aux.mean()).backward()
    for a, b in zip(task_only.moe_layers(), model.moe_layers()):
        torch.testing.assert_close(a.route_mass, b.route_mass)
        assert a.route_mass.sum() > 0
        assert not torch.equal(a.router.weight.grad, b.router.weight.grad)
    for a, b in zip(model.parameters(), joint.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


@pytest.mark.parametrize("alg,builder", [
    ("expert_e7", ExpertManifold), ("expert_craft", ExpertCRAFT), ("expert_fedavg", ExpertFedAvg)])
def test_client_rounds(alg, builder, tmp_path):
    torch.manual_seed(77)
    cfg = config(alg=alg, dim=16, m=4, frac=2, bs=2, output_dir=str(tmp_path))
    cfg.sample_weights = [.25] * 4
    model = base.init_model(cfg)
    assert isinstance(model, base.SwitchSmall8)
    agg = builder(cfg, model)
    assert len(agg.expert_group_ids) == 48
    server = Namespace(model=model, state=model.state_dict(), cfg=cfg)
    clients = base.Clients(cfg, {"train": list(zip(torch.randint(1, 25, (8, 6)), torch.arange(8) % 2)),
                                 "split_dict": {i: [2*i, 2*i+1] for i in range(4)}})
    for t, ids in enumerate(([0, 1], [2, 3])):
        uploads = clients.local_update(model, ids, t)
        metrics = base._aggregate_train_metrics(uploads["client_train_metrics"])
        assert metrics["avg_train_aux_loss"] > 0
        assert metrics["avg_train_loss"] == pytest.approx(metrics["avg_train_task_loss"] +
                                                         metrics["avg_train_aux_loss"])
        agg.aggregate(server, uploads)
        assert all(torch.isfinite(p).all() for p in model.parameters())
    if alg == "expert_e7":
        assert any(row["cached"] for row in agg.rows)


def test_removed_encoder_rejected(monkeypatch):
    with pytest.raises(ValueError, match="text_arch"):
        config(text_arch="legacy")
    monkeypatch.setattr(sys, "argv", ["entry", "--dataset", "sst2", "--text_arch", "legacy"])
    with pytest.raises(SystemExit):
        base.args_parser()


def test_explicit_small8_matches_default():
    torch.manual_seed(77)
    default = base.SwitchSmall8(config())
    torch.manual_seed(77)
    explicit = base.SwitchSmall8(config(text_arch="small8"))
    for name, value in default.state_dict().items():
        assert torch.equal(value, explicit.state_dict()[name])
