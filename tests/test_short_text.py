"""Offline tests for the four single-text classification tasks."""
import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base


@pytest.mark.parametrize("alias,name,counts,splits", [
    ("SNIPS", "snips", (7, 13784, 700), ("train", "dev")),
    ("Emotion", "emotion", (6, 18000, 2000), ("train", "validation")),
    ("TREC-6", "trec6", (6, 5452, 500), ("train",)),
    ("SUBJ", "subj", (2, 8000, 2000), ("train",)),
])
def test_short_task_setup(alias, name, counts, splits):
    for alg in ("expert_e7", "expert_craft", "expert_fedavg"):
        cfg = base.load_cfg(argparse.Namespace(dataset=alias), alg)
        assert cfg.dataset == name and base.DATASETS[name] == counts
        assert base._SHORT_TEXT[name][1] == splits
        assert (cfg.m, cfg.frac, cfg.min_samples) == (200, 20, 5)
        assert (cfg.optimizer, cfg.lr, cfg.weight_decay) == ("sgd", 0.005, 0.0)
        assert (cfg.T, cfg.seed, cfg.partition, cfg.dir_alpha) == (500, 77, "dir", 0.1)
        assert (cfg.E, cfg.bs, cfg.server_eval_bs) == (1, 20, 256)
        assert (cfg.lr_schedule, cfg.lr_decay) == ("exp", 0.999)
        assert (cfg.num_classes, cfg.max_length, cfg.text_arch) == (counts[0], 64, "small8")


def test_short_formats(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(base, "_text_file", lambda root, key: root / key)
    for name in base._SHORT_TEXT:
        (tmp_path / name).mkdir()
    snips = tmp_path / "snips/test"
    snips.mkdir()
    (snips / "seq.in").write_text("rain today?\n", encoding="utf-8")
    (snips / "label").write_text("GetWeather\n", encoding="utf-8")
    assert list(base._short_examples(tmp_path, "snips", "test")) == [("rain today?", 2)]
    (snips / "label").write_text("GetWeather\nPlayMusic\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(base._short_examples(tmp_path, "snips", "test"))

    (tmp_path / "trec6/TREC_10.label").write_bytes(b"LOC:city Where is Paris ?\n")
    assert list(base._short_examples(tmp_path, "trec6", "test")) == [("Where is Paris ?", 4)]
    (tmp_path / "subj/test.jsonl").write_text('{"text":"good","label":1}', encoding="utf-8")
    assert list(base._short_examples(tmp_path, "subj", "test")) == [("good", 1)]
    pq.write_table(pa.table({"text": ["hello"], "label": [5]}),
                   tmp_path / "emotion/validation-00000-of-00001.parquet")
    assert list(base._short_examples(tmp_path, "emotion", "validation")) == [("hello", 5)]
