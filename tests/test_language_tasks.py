"""Offline checks for task encoding and question-level aggregation."""
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = "[PAD] [CLS] [SEP] [unused0] [unused1] a b c d e f g h"
    tok = Tokenizer(models.WordLevel(dict(zip(words.split(), range(13)))))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


@pytest.mark.parametrize("name,canonical,limit,partition", [
    ("OpenBookQA", "obqa", 128, "dir"), ("WiC", "wic", 128, "dir"),
    ("BoolQ", "boolq", 256, "dir"), ("sst2", "sst2", 64, "dir"),
    ("sst5", "sst5", 64, "dir"), ("agnews", "agnews", 128, "dir"),
])
def test_task_defaults(name, canonical, limit, partition):
    cfg = base.load_cfg(Namespace(dataset=name), algorithm_name="expert_e7")
    assert (cfg.dataset, cfg.max_length, cfg.partition) == (canonical, limit, partition)
    assert cfg.model == "switch_transformer" and cfg.min_samples == (20 if name == "agnews" else 5)
    assert (cfg.m, cfg.frac) == (200, 20)
    assert (cfg.optimizer, cfg.lr, cfg.weight_decay) == ("sgd", 0.005, 0.0)
    cfg = base.load_cfg(Namespace(dataset=name, m=50, frac=7, dir_alpha=.3), algorithm_name="expert_e7")
    assert (cfg.m, cfg.frac, cfg.dir_alpha) == (50, 7, .3)


def test_explicit_adamw_defaults():
    cfg = base.load_cfg(Namespace(dataset="sst2", optimizer="adamw"), algorithm_name="expert_e7")
    assert (cfg.optimizer, cfg.lr, cfg.weight_decay) == ("adamw", 0.0003, 0.01)


def test_wic_keeps_both_marked_occurrences(tokenizer):
    row = dict(sentence1="a b c d e f", sentence2="e f g h", label=1,
               start1=8, end1=9, start2=0, end2=1)
    ids, label, sizes = base._encode_task(row, "wic", tokenizer, 9)
    assert ids == [1, 3, 9, 4, 2, 3, 9, 4, 2]
    assert label == 1 and sizes == [17]


def test_boolq_question_and_label(tokenizer):
    row = dict(question="a b", passage="c d e f g", label=0)
    ids, label, sizes = base._encode_task(row, "boolq", tokenizer, 7)
    assert ids == [1, 5, 6, 2, 7, 8, 2] and label == 0 and sizes == [10]
    with pytest.raises(ValueError):
        base._encode_task(dict(row, label=-1), "boolq", tokenizer, 7)


def test_obqa_question_batch_and_shared_scorer(tmp_path, tokenizer):
    import pyarrow as pa
    import pyarrow.parquet as pq

    choices = dict(label=["D", "B", "A", "C"], text=["d", "b c", "a", "c"])
    row = dict(question_stem="a b", choices=choices, answerKey="A")
    path = tmp_path / "questions.parquet"
    pq.write_table(pa.Table.from_pylist([row, dict(row, answerKey="D")]), path)
    ds = base.TaskDataset([path], "obqa", tokenizer, 8)
    x, y = base._pad_text([ds[0], ds[1]])
    assert x.shape == (2, 4, 7) and y.tolist() == [2, 0]
    assert x[0, 0].tolist() == [1, 5, 6, 2, 8, 2, 0]
    cfg = base.load_cfg(Namespace(dataset="obqa", partition="dir", dim=8),
                        algorithm_name="expert_e7")
    assert cfg.partition == "dir"
    model = base.SwitchSmall8(cfg).eval()
    logits = model(x)
    assert logits.shape == (2, 4)
    order = [3, 1, 0, 2]
    torch.testing.assert_close(model(x[:, order]), logits[:, order])
    torch.nn.functional.cross_entropy(logits, y).backward()
    assert torch.isfinite(model.head.weight.grad).all()


@pytest.mark.parametrize("name", ["obqa", "wic", "boolq"])
def test_training_and_evaluation_files(name, tokenizer, tmp_path, monkeypatch):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    monkeypatch.setattr(base, "_text_file", lambda root, key: path if key == path.name else key)
    seen = []

    def capture(paths, dataset, tok, limit):
        seen.append(paths)
        return Namespace(stats={})

    monkeypatch.setattr(base, "TaskDataset", capture)
    cfg = Namespace(dataset=name, vocab_size=tokenizer.get_vocab_size(), max_length=128)
    base._load_text(cfg, tmp_path)
    folder = "main" if name == "obqa" else name
    train = ["train", "validation"] if name == "obqa" else ["train"]
    evaluation = "test" if name == "obqa" else "validation"
    assert cfg.train_splits == train and cfg.server_eval_split == evaluation
    assert seen == [[f"{folder}/{split}-00000-of-00001.parquet" for split in splits]
                    for splits in (train, [evaluation])]
