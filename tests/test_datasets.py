"""Offline dataset, padding and cross-algorithm integration checks."""
import argparse
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
from expert_craft import ExpertCRAFT
from expert_fedavg import ExpertFedAvg
from expert_joint_craft import ExpertJointCRAFT
from expert_manifold import ExpertManifold


def settings(name, **overrides):
    return base.load_cfg(argparse.Namespace(dataset=name, device="cpu", **overrides),
                         "expert_manifold")


@pytest.mark.parametrize("name,classes,length", [
    ("cifar10", 10, None), ("CIFAR-100", 100, None), ("AG News", 4, 128),
    ("SST-2", 2, 64), ("sst5", 5, 64),
])
def test_presets(name, classes, length):
    cfg = settings(name)
    assert (cfg.dim, cfg.depth, cfg.num_heads, cfg.num_experts, cfg.top_k) == (128, 6, 4, 4, 2)
    assert (cfg.m, cfg.frac, cfg.min_samples) == (
        (100, 10, 5) if cfg.dataset.startswith("sst") else (200, 20, 20))
    assert (cfg.num_classes, cfg.get("max_length")) == (classes, length)
    assert (cfg.T, cfg.E, cfg.bs, cfg.dir_alpha) == (500, 1, 20, 0.1)
    if length:
        assert (cfg.model, cfg.optimizer, cfg.lr) == ("switch_transformer", "adamw", 0.0003)
    else:
        assert (cfg.model, cfg.optimizer, cfg.lr) == ("switch_vit", "sgd", 0.005)


def test_override_and_mismatch():
    cfg = settings("sst2", m=200, frac=20, min_samples=8, optimizer="SGD", lr=.002)
    assert (cfg.m, cfg.frac, cfg.min_samples, cfg.lr, cfg.weight_decay) == (200, 20, 8, .002, 0)
    with pytest.raises(ValueError, match="requires"):
        settings("agnews", model="switch_vit")


def test_text_parsing_and_truncation():
    lines = "0 terrible\n1 bad\n2 neutral\n3 good\n4 amazing\n"
    assert [y for _, y in base._text_examples(io.StringIO(lines), "sst5")] == list(range(5))
    assert list(base._text_examples(io.StringIO('4,"one,two",three'), "agnews")) == [
        ("one,two three", 3)]
    tok = SimpleNamespace(encode_batch=lambda texts: [
        SimpleNamespace(ids=[101, 1, 2, 3, 102]), SimpleNamespace(ids=[101, 4, 102])])
    ds = base.TextDataset([("a", 1), ("b", 0)], tok, 4)
    x, y = base._pad_text([ds[0], ds[1]])
    assert x.tolist() == [[101, 1, 2, 102], [101, 4, 102, 0]]
    assert y.tolist() == [1, 0] and ds.stats["truncated"] == 1


def test_padding_does_not_route_or_change_cls():
    torch.set_num_threads(1)
    cfg = settings("sst5", dim=16)
    model = base.SwitchTransformer(cfg).eval()
    ids = torch.tensor([[101, 4, 102, 0], [101, 6, 7, 102]])
    logits = model(ids)
    base.enable_dispatch_counting(model, True)
    padded = model(torch.nn.functional.pad(ids, (0, 5)))
    torch.testing.assert_close(logits, padded)
    assert all(sum(counts) == 14 for counts in base.collect_layer_token_counts(model).values())
    padded.sum().backward()
    assert model.embedding.weight.grad[0].count_nonzero() == 0


@pytest.mark.parametrize("algorithm", [ExpertFedAvg, ExpertCRAFT, ExpertJointCRAFT, ExpertManifold])
@pytest.mark.parametrize("factorized", [False, True])
def test_text_federated_round(algorithm, factorized):
    torch.set_num_threads(1)
    extra = dict(embedding_dim=8, optimizer="sgd") if factorized else {}
    cfg = settings("sst2", dim=16, m=2, frac=2, **extra)
    cfg.vocab_size = 128
    cfg.sample_weights = [.5, .5]
    train = [(torch.tensor([101, i + 1, 102] + [102] * (i % 2)), i % 2) for i in range(4)]
    data = dict(train=train, split_dict={"train": {0: [0, 1], 1: [2, 3]}})
    model = base.SwitchTransformer(cfg)
    model.loss = base.get_loss_func(cfg)
    server = SimpleNamespace(model=model, state=model.state_dict(), cfg=cfg)
    alg = algorithm(cfg, model)
    assert isinstance(base.init_optimizer(cfg, model, 0), torch.optim.SGD if factorized else torch.optim.AdamW)
    clients = base.Clients(cfg, data)
    uploads = clients.local_update(model, [0, 1], 0)
    expected = base.sample_weighted_fedavg_state(
        server.state, uploads["models"], [0, 1], cfg.sample_weights, 1.)
    alg.aggregate(server, uploads)
    assert len(alg.expert_group_ids) == (12 if algorithm == ExpertJointCRAFT else 24)
    assert torch.equal(expected["embedding.weight"], server.state["embedding.weight"])
    if factorized:
        assert torch.equal(expected["embedding_proj.weight"], server.state["embedding_proj.weight"])
    else:
        assert "embedding_proj.weight" not in server.state
    assert torch.isfinite(model(train[0][0].unsqueeze(0))).all()


def test_cifar100_pipeline(monkeypatch):
    cfg = settings("cifar100", m=5, frac=2, min_samples=5, dim=16)
    monkeypatch.setitem(base.DATASETS, "cifar100", (100, 200, 100))

    def fake_cifar(root, train, download):
        labels = list(range(100)) * (2 if train else 1)
        return SimpleNamespace(data=np.zeros((len(labels), 32, 32, 3), dtype=np.uint8),
                               targets=labels)

    monkeypatch.setattr(base.datasets, "CIFAR100", fake_cifar)
    ds = base.init_dataset(cfg)
    idx = list(ds["split_dict"]["train"].values())
    assert min(map(len, idx)) >= 5
    assert sorted(np.concatenate(idx)) == list(range(200))
    image, label = ds["server_test"][99]
    assert label == 99 and base.build_switch_vit(cfg)(image[None]).shape == (1, 100)


def mock_text_files(monkeypatch, cfg):
    import tokenizers

    tok = SimpleNamespace(no_padding=lambda: None, no_truncation=lambda: None,
                          token_to_id=lambda token: 0, get_vocab_size=lambda: cfg.vocab_size,
                          encode_batch=lambda texts: [SimpleNamespace(ids=[101, 102]) for _ in texts])
    monkeypatch.setattr(tokenizers, "Tokenizer", SimpleNamespace(from_file=lambda path: tok))
    monkeypatch.setattr(base, "_text_file", lambda root, name: root / name)


def test_sst5_uses_dev_for_training_only(monkeypatch, tmp_path):
    cfg = settings("sst5")
    assert base.DATASETS["sst5"] == (5, 9645, 2210)
    mock_text_files(monkeypatch, cfg)
    for split, labels in [("train", [0, 1]), ("dev", [2]), ("test", [3, 4])]:
        (tmp_path / f"stsa.fine.{split}").write_text(
            "".join(f"{label} text\n" for label in labels), encoding="utf-8")
    train, evaluation = base._load_text(cfg, tmp_path)
    assert train.labels.tolist() == [0, 1, 2]
    assert evaluation.labels.tolist() == [3, 4]
    assert cfg.server_eval_split == "test"


def test_glue_sst2_splits(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    cfg = settings("sst2")
    assert base.DATASETS["sst2"] == (2, 67349, 872)
    mock_text_files(monkeypatch, cfg)
    for split, labels in [("train", [0, 1, 0]), ("validation", [1, 1])]:
        pq.write_table(pa.table({"sentence": ["text"] * len(labels), "label": labels}),
                       tmp_path / f"{split}-00000-of-00001.parquet")
    train, evaluation = base._load_text(cfg, tmp_path)
    assert train.labels.tolist() == [0, 1, 0]
    assert evaluation.labels.tolist() == [1, 1]
    assert cfg.server_eval_split == "validation"


def test_agnews_e32():
    path = Path(__file__).resolve().parents[1] / "cfgs/agnews_e32_sgd.yaml"
    cfg = settings("agnews", cfg=str(path))
    model = base.SwitchTransformer(cfg)
    assert model.embedding.weight.shape == (30522, 32)
    assert model.embedding_proj.weight.shape == (128, 32)
    assert sum(p.numel() for p in model.parameters()) == 3374544
    assert (cfg.optimizer, cfg.lr, cfg.lr_decay) == ("sgd", .005, .999)
    with pytest.raises(ValueError, match="embedding_dim"):
        settings("agnews", embedding_dim=0)
