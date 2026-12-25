"""Algorithm defaults and option precedence, without loading any datasets."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
import expert_manifold as e7
import expert_semantic_bias as semantic


def parse(monkeypatch, name, *options):
    monkeypatch.setattr(sys, "argv", ["entry", *options])
    return base.load_cfg(base.args_parser(name), algorithm_name=name)


def test_e7_precedence(monkeypatch, tmp_path):
    path = tmp_path / "e7.yaml"
    path.write_text("history_window: 15\nmemory_decay: 0.75\nmax_angle: 0.2\nserver_lr: 0.3\n")
    monkeypatch.setattr(sys, "argv", ["entry", "--cfg", str(path), "--max_angle", "0",
                                     "--server_lr", "0.4"])
    seen = []
    monkeypatch.setattr(base, "run_experiment", lambda cfg, builder: seen.append(cfg))
    e7.main()
    cfg = seen[0]
    assert (cfg.history_window, cfg.memory_decay, cfg.max_angle, cfg.server_lr) == (15, .75, 0., .4)
    assert "acg_beta" not in cfg


def test_semantic_precedence(monkeypatch, tmp_path):
    path = tmp_path / "semantic.yaml"
    path.write_text("acg_beta: 0.7\nsemantic_warmup: 5\nsemantic_strength: 2.0\n")
    cfg = parse(monkeypatch, semantic.ALGORITHM_NAME, "--cfg", str(path),
                "--semantic_strength", "0", "--semantic_max_ratio", "0.6")
    assert (cfg.acg_beta, cfg.semantic_warmup, cfg.semantic_strength) == (.7, 5, 0.)
    assert (cfg.semantic_max_ratio, cfg.semantic_decay, cfg.semantic_ridge) == (.6, .95, .001)
    assert cfg.server_lr == cfg.shared_server_lr == 1.
    assert cfg.expert_rho_mode == "uniform"
    assert "history_window" not in cfg


@pytest.mark.parametrize("name", ["expert_fedavg", "expert_craft", "expert_joint_craft"])
def test_shared_only(monkeypatch, name):
    cfg = parse(monkeypatch, name)
    assert cfg.server_lr == .1 and cfg.shared_server_lr == 1.
    assert cfg.expert_rho_mode == "sample_count"
    assert "history_window" not in cfg and "semantic_strength" not in cfg
    with pytest.raises(SystemExit):
        parse(monkeypatch, name, "--semantic_strength", "2")


@pytest.mark.parametrize("name", ["expert_fedavg", "expert_craft", "expert_joint_craft",
                                  e7.ALGORITHM_NAME, semantic.ALGORITHM_NAME])
def test_entry_owns_algorithm_identity(monkeypatch, tmp_path, name):
    path = tmp_path / "old.yaml"
    path.write_text("alg: craft\n")
    baseline = parse(monkeypatch, name)
    assert parse(monkeypatch, name, "--cfg", str(path)).alg == name
    assert parse(monkeypatch, name, "--alg", "fedavg").alg == name
    expected = "unified" if name == semantic.ALGORITHM_NAME else "legacy"
    assert baseline.shared_step_policy == expected
    assert parse(monkeypatch, name, "--dataset", "sst2").shared_step_policy == "unified"
    assert parse(monkeypatch, name, "--shared_server_lr", "1").shared_step_policy == "unified"


def test_new_entry_needs_no_whitelist(monkeypatch):
    assert parse(monkeypatch, "custom_expert").alg == "custom_expert"
    with pytest.raises(ValueError, match="algorithm_name"):
        parse(monkeypatch, "")
