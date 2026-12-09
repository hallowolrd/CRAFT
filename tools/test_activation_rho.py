"""Acceptance checks for the activation-frequency rho variant of expert_craft."""

import sys

import torch
from omegaconf import OmegaConf

from fed.expert_craft import ExpertCRAFT, parse_expert_group_key
from fed.switch_vit import SwitchViT

CFG_PATH = "/home/hmw/Project/CRAFT/cfgs/cifar10_switch_vit_official.yaml"


def build_cfg():
    cfg = OmegaConf.load(CFG_PATH)
    cfg.num_classes = 10
    cfg.device = "cpu"
    cfg.dir_res = None
    cfg.save_freq = 25
    cfg.expert_rho_mode = "activation_count"
    cfg.server_lr = 0.1
    cfg.shared_server_lr = 1.0
    cfg.m = 1000
    cfg.rho = [1.0 / 1000] * 1000
    return cfg


def check_counts(cfg):
    model = SwitchViT(cfg).eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        base = model(x)

    moe = model.moe_layers()
    for module in moe:
        module.collect_dispatch_counts = True
        module.reset_dispatch_counts()
    with torch.no_grad():
        counted = model(x)

    assert torch.equal(base, counted), "counting changed the forward output"
    expected = 4 * (32 // int(cfg.patch_size)) ** 2 + 4  # 4 images x (64 patches + 1 CLS)
    for index, module in enumerate(moe):
        total = sum(module.expert_dispatch_counts)
        assert total == expected * 2, (
            f"layer {index}: dispatched {total}, expected {expected * 2}"
        )
        assert len(module.expert_dispatch_counts) == int(cfg.num_experts)

    from fed.client import collect_layer_token_counts

    counts = collect_layer_token_counts(model)
    assert sorted(counts) == [1, 3, 5], f"unexpected MoE block indices: {sorted(counts)}"
    print(
        f"[1] forward unchanged, per-layer dispatch totals = {expected * 2} "
        f"(= 65 tokens x 4 images x top-2), blocks {sorted(counts)}"
    )
    return counts


def check_hand_example(cfg):
    model = SwitchViT(cfg)
    craft = ExpertCRAFT(cfg, model)

    token_counts = {
        0: {1: [100, 500, 0, 0]},
        1: {1: [300, 500, 0, 0]},
        2: {1: [600, 500, 0, 0]},
    }
    selected = [0, 1, 2]
    width = 64
    generator = torch.Generator().manual_seed(0)
    updates = torch.randn(3, width, generator=generator)
    updates[2] = 0.0  # third client sends a zero update for this group

    weights = craft._activation_client_weights(
        group_key="blocks.1.ffn.experts.0.fc1",
        token_counts=token_counts,
        selected_client_ids=selected,
        like=updates,
    )
    assert torch.allclose(weights, torch.tensor([0.1, 0.3, 0.6])), weights

    delta = craft._solve_layer_group_update(
        layer_client_updates=updates,
        selected_client_weights=weights,
        previous_layer_update=None,
    )
    directions = updates[:2] / updates[:2].norm(dim=1, keepdim=True)
    achieved = directions @ delta
    assert torch.allclose(achieved, torch.tensor([0.25, 0.75]), atol=1e-5), achieved
    print(f"[2] hand example: raw rho {weights.tolist()} -> achieved {achieved.tolist()}")
    print(f"    block/expert parsed from key: {parse_expert_group_key('blocks.1.ffn.experts.0.fc1')}")


def check_proportional(cfg):
    model = SwitchViT(cfg)
    craft = ExpertCRAFT(cfg, model)
    selected = [0, 1, 2]
    craft.cfg.rho = [0.0] * 1000
    for client_id, images in zip(selected, (100, 300, 600), strict=True):
        craft.cfg.rho[client_id] = images / 1000.0

    # Routing share identical across clients -> counts proportional to images.
    token_counts = {
        0: {1: [200, 0, 0, 0], 3: [200, 0, 0, 0]},
        1: {1: [600, 0, 0, 0], 3: [600, 0, 0, 0]},
        2: {1: [1200, 0, 0, 0], 3: [1200, 0, 0, 0]},
    }
    like = torch.zeros(3, 8)
    for key in ("blocks.1.ffn.experts.0.fc1", "blocks.3.ffn.experts.0.fc2"):
        act = craft._activation_client_weights(key, token_counts, selected, like)
        sample = craft._make_selected_client_weights(craft.cfg.rho, selected, like)
        assert torch.allclose(act, sample, atol=1e-7), (act, sample)
    print(f"[3] proportional counts -> activation rho == sample rho: {sample.tolist()}")


def check_routing_skew(cfg):
    model = SwitchViT(cfg)
    craft = ExpertCRAFT(cfg, model)
    selected = [0, 1, 2]
    craft.cfg.rho = [0.0] * 1000
    for client_id, images in zip(selected, (500, 500, 500), strict=True):
        craft.cfg.rho[client_id] = images / 1500.0
    # Same image count, but client 2 sends most tokens to expert 0.
    token_counts = {
        0: {1: [100, 0, 0, 0]},
        1: {1: [100, 0, 0, 0]},
        2: {1: [800, 0, 0, 0]},
    }
    like = torch.zeros(3, 8)
    act = craft._activation_client_weights("blocks.1.ffn.experts.0.fc1", token_counts, selected, like)
    sample = craft._make_selected_client_weights(craft.cfg.rho, selected, like)
    print(f"[4] same images, skewed routing: sample {sample.tolist()} vs activation {act.tolist()}")


if __name__ == "__main__":
    cfg = build_cfg()
    check_counts(cfg)
    check_hand_example(cfg)
    check_proportional(cfg)
    check_routing_skew(cfg)
    print("ALL_CHECKS_PASSED")
    sys.exit(0)
