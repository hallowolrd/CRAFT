import hashlib
import io
import sys
import tarfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base


def test_cinic_config():
    cfg = base.load_cfg(Namespace(dataset="CINIC-10"), algorithm_name="expert_e7")
    assert (cfg.dataset, cfg.model, cfg.num_classes) == ("cinic10", "switch_vit", 10)
    assert (cfg.m, cfg.frac, cfg.dir_alpha, cfg.optimizer, cfg.lr) == (200, 20, .1, "sgd", .005)
    assert base.DATASETS[cfg.dataset] == (10, 180000, 90000)


def test_cinic_cache_and_split(tmp_path, monkeypatch):
    # A single PNG per class and split exercises the actual download/cache path.
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for split, color in zip(("train", "valid", "test"), (10, 100, 200)):
            pic = io.BytesIO()
            Image.new("RGB", (32, 32), (color,) * 3).save(pic, "PNG")
            for label in base._CINIC_CLASSES:
                member = tarfile.TarInfo(f"{split}/{label}/one.png")
                member.size = pic.tell()
                tar.addfile(member, io.BytesIO(pic.getvalue()))
    monkeypatch.setattr(base, "_CINIC_URL", archive.as_uri())
    monkeypatch.setattr(base, "_CINIC_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(base, "_CINIC_PER_CLASS", 1)
    monkeypatch.setitem(base.DATASETS, "cinic10", (10, 20, 10))
    cfg = base.load_cfg(Namespace(dataset="cinic10", dataset_root=str(tmp_path), m=2,
                                  frac=1, dir_alpha=.5, min_samples=1), algorithm_name="expert_e7")
    data = base.init_dataset(cfg)
    assert cfg.train_splits == ["train", "valid"] and cfg.server_eval_split == "test"
    assert sorted(np.concatenate(list(data["split_dict"]["train"].values()))) == list(range(20))
    assert data["train"].labels.tolist() == list(range(10)) * 2
    assert data["train"][10][1] == 0
    image, label = data["server_test"][9]
    assert image.shape == (3, 32, 32) and label == 9
    torch.testing.assert_close(image, data["test"][9][0])
    archive.unlink()
    assert base._cinic_directory(tmp_path) == tmp_path / "CINIC-10"
    assert base._cinic_directory(tmp_path / "CINIC-10") == tmp_path / "CINIC-10"


def test_cinic_rejects_bad_archive(tmp_path):
    (tmp_path / "CINIC-10.tar.gz").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="Unexpected contents"):
        base._cinic_directory(tmp_path)
    assert not (tmp_path / "CINIC-10").exists()
