"""Standalone checks for the expert-only CRAFT aggregator (B group).

Run:  python tools/verify_expert_craft.py

Checks
  1. the CRAFT layer groups partition the flattened state exactly (no gap, no
     overlap) and cover all 9,504,278 parameters;
  2. the expert side is exactly 24 groups / 6,306,816 parameters and no router
     tensor is inside the expert set;
  3. with the same round-start model and the same client uploads, the shared
     parameters match ``Server._aggregate_fedavg`` (server_lr=1.0) bitwise;
  4. given the same previous expert directions, the expert parameters match the
     original ``CRAFT`` solver bitwise, for a fresh round and for a round that
     carries history.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fed.craft import CRAFT  # noqa: E402
from fed.expert_craft import EXPERT_PARAM_PATTERN, ExpertCRAFT  # noqa: E402
from fed.server import Server  # noqa: E402
from fed.switch_vit import build_switch_vit  # noqa: E402

EXPECTED_TOTAL = 9_504_278
EXPECTED_EXPERT_GROUPS = 24
EXPECTED_EXPERT_NUMEL = 6_306_816

failures = []


def check(condition, message):
    """Record and print one assertion."""
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    if not condition:
        failures.append(message)


def load_cfg(alg, server_lr, shared_server_lr=None):
    """Load the SwitchViT config for one aggregation rule."""
    cfg = OmegaConf.load(str(ROOT / "cfgs" / "cifar10_switch_vit.yaml"))
    cfg.num_classes = 10
    cfg.device = "cpu"
    cfg.alg = alg
    cfg.server_lr = server_lr
    if shared_server_lr is not None:
        cfg.shared_server_lr = shared_server_lr
    cfg.m = 1000
    rng = np.random.default_rng(0)
    cfg.rho = rng.integers(20, 100, size=cfg.m).astype(float).tolist()
    return cfg


def fake_res_clients(model, selected, scale, zero_clients=(), zero_group=None):
    """Build synthetic client states: global weights plus a random delta."""
    state = model.state_dict()
    models = {}
    for position, client_id in enumerate(selected):
        upload = {}
        for name, tensor in state.items():
            if not tensor.is_floating_point():
                upload[name] = tensor.clone()
                continue
            if client_id in zero_clients:
                upload[name] = tensor.clone()
                continue
            delta = torch.randn_like(tensor) * scale
            if zero_group is not None and position == 0 and name.startswith(zero_group):
                delta = torch.zeros_like(tensor)
            upload[name] = tensor + delta
        models[client_id] = upload
    return {"models": models, "selected_clients": list(selected)}


class _ServerStub:
    """Minimal stand-in for Server so production methods can be reused as-is."""

    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model
        self.state = model.state_dict()


def max_abs_diff(state_a, state_b, names):
    """Return the largest absolute difference over ``names``."""
    return max(float((state_a[n] - state_b[n]).abs().max()) for n in names)


def main():
    """Run every check and exit non-zero if any of them fails."""
    torch.manual_seed(0)
    cfg_ec = load_cfg("expert_craft", server_lr=0.1, shared_server_lr=1.0)
    cfg_craft = load_cfg("craft", server_lr=0.1)
    cfg_fed = load_cfg("fedavg", server_lr=1.0)

    base_model = build_switch_vit(cfg_ec)
    n_params = sum(p.numel() for p in base_model.parameters())
    check(n_params == EXPECTED_TOTAL, f"model parameters = {n_params:,} (expect {EXPECTED_TOTAL:,})")

    model_ec = copy.deepcopy(base_model)
    model_craft = copy.deepcopy(base_model)
    model_fed = copy.deepcopy(base_model)

    ec = ExpertCRAFT(cfg_ec, model_ec)
    craft = CRAFT(cfg_craft, model_craft)

    print()
    check(len(ec.groups) == 68, f"CRAFT layer groups = {len(ec.groups)} (expect 68)")
    check(ec.total_numel == EXPECTED_TOTAL, f"group coverage = {ec.total_numel:,} params")

    coverage = np.zeros(ec.flat_update_size, dtype=np.int8)
    for group in ec.groups:
        coverage[group["slice"]] += 1
    check(int(coverage.min()) == 1 and int(coverage.max()) == 1,
          f"groups partition the flat state exactly (min={int(coverage.min())}, max={int(coverage.max())})")

    check(len(ec.expert_group_ids) == EXPECTED_EXPERT_GROUPS,
          f"expert groups = {len(ec.expert_group_ids)} (expect {EXPECTED_EXPERT_GROUPS})")
    check(ec.expert_numel == EXPECTED_EXPERT_NUMEL,
          f"expert parameters = {ec.expert_numel:,} (expect {EXPECTED_EXPERT_NUMEL:,})")

    expected_keys = {
        f"blocks.{b}.ffn.experts.{e}.fc{c}"
        for b in (1, 3, 5) for e in range(4) for c in (1, 2)
    }
    actual_keys = {ec.groups[i]["key"] for i in ec.expert_group_ids}
    check(actual_keys == expected_keys, "expert groups are exactly blocks 2/4/6 x 4 experts x fc1/fc2")
    check(all(EXPERT_PARAM_PATTERN.match(n) for n in ec.expert_names),
          f"expert tensor names all match the expert pattern ({len(ec.expert_names)} tensors)")
    check(not any(name.endswith(("router.weight", "router.bias")) for name in ec.expert_names),
          "no router tensor is inside the expert set")
    router_groups = [g for g in ec.groups if g["key"].endswith(".ffn.router")]
    check(len(router_groups) == 3 and all(not g["is_expert"] for g in router_groups),
          f"router groups go to FedAvg ({[g['key'] for g in router_groups]})")

    shared_names = [n for g in ec.groups if not g["is_expert"] for n in g["names"]]
    expert_names = [n for g in ec.groups if g["is_expert"] for n in g["names"]]
    print(f"       shared tensors: {len(shared_names)} | expert tensors: {len(expert_names)}")

    stub_ec = _ServerStub(cfg_ec, model_ec)
    stub_craft = _ServerStub(cfg_craft, model_craft)
    stub_fed = _ServerStub(cfg_fed, model_fed)

    selected = [3, 17, 42, 99, 128, 256, 777, 901]
    print()
    for round_index, (scale, zero_clients) in enumerate(
        [(2e-3, ()), (5e-3, (42,))], start=1
    ):
        res = fake_res_clients(
            base_model, selected, scale,
            zero_clients=zero_clients,
            zero_group="blocks.3.ffn.experts.1.fc2" if round_index == 2 else None,
        )
        if round_index == 2:
            # Hand the original CRAFT the same expert history as expert_craft.
            flat_history = torch.zeros(ec.flat_update_size, dtype=torch.float32)
            for group in ec.groups:
                if group["is_expert"]:
                    flat_history[group["slice"]] = ec.previous_expert_updates[group["key"]]
            craft.previous_aggregate_update = flat_history

        ec.aggregate(stub_ec, res)
        craft.aggregate(stub_craft, res)
        Server._aggregate_fedavg(stub_fed, res)

        shared_diff = max_abs_diff(stub_ec.state, stub_fed.state, shared_names)
        expert_diff = max_abs_diff(stub_ec.state, stub_craft.state, expert_names)
        check(shared_diff == 0.0,
              f"round {round_index}: shared params identical to FedAvg (max diff {shared_diff:.3e})")
        check(expert_diff == 0.0,
              f"round {round_index}: expert params identical to CRAFT (max diff {expert_diff:.3e})")

        finite = all(torch.isfinite(t).all() for t in ec.previous_expert_updates.values())
        check(finite and len(ec.previous_expert_updates) == EXPECTED_EXPERT_GROUPS,
              f"round {round_index}: {len(ec.previous_expert_updates)} expert directions, all finite")
        norm_sum = sum(float(t.norm()) for t in ec.previous_expert_updates.values())
        check(norm_sum > 0, f"round {round_index}: expert history norm = {norm_sum:.4f}")

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
