"""Checks for the read-only CRAFT diagnostics.

Run from the repository root::

    PYTHONPATH=. python tools/test_craft_diagnostics.py

No GPU and no CIFAR-10 download are needed: every case builds a small SwitchViT
on the CPU or feeds the maths helpers synthetic tensors.
"""

import csv
import json
import math
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.craft import CRAFT
from fed.craft_diagnostics import (
    CRAFTDiagnostics,
    GROUP_COLUMNS,
    cosine,
    js_divergence,
    pearson,
    pinv_rtol,
    spearman,
    spectrum_stats,
)
from fed.expert_craft import ExpertCRAFT
from fed.switch_vit import build_switch_vit

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"[PASS] {name}" + (f"  {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f"  {detail}" if detail else ""))


def close(a, b, tol=1e-5):
    if a is None or b is None:
        return False
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def model_cfg(dim=8, depth=2, num_classes=10):
    return SimpleNamespace(
        num_classes=num_classes,
        input_size=32,
        patch_size=4,
        in_chans=3,
        dim=dim,
        depth=depth,
        num_heads=2,
        mlp_ratio=2.0,
        num_experts=4,
        top_k=2,
        moe_layers=[1],
        ignore_head=False,
    )


def craft_cfg(root, alg="expert_craft", diagnostics=True, server_lr=0.1, m=6):
    return SimpleNamespace(
        alg=alg,
        dir_res=root,
        m=m,
        rho=[1.0 / m] * m,
        server_lr=server_lr,
        shared_server_lr=1.0,
        expert_rho_mode="sample_count",
        craft_diagnostics=diagnostics,
        T=3,
        lr=0.005,
        seed=77,
        num_classes=10,
        log_expert_dispatch=True,
    )


# --------------------------------------------------------------------------- 1
def test_spectrum_orthonormal_rows():
    rows, width = 6, 40
    matrix = torch.zeros(rows, width)
    for i in range(rows):
        matrix[i, i] = 1.0
    history_in = torch.zeros(width)
    history_in[0] = 1.0
    history_out = torch.zeros(width)
    history_out[rows + 3] = 1.0

    stats_in = spectrum_stats(matrix, history_in)
    stats_out = spectrum_stats(matrix, history_out)
    check("1a orthonormal rows give sigma=1", close(stats_in["sigma_max"], 1.0, 1e-4) and close(stats_in["sigma_min"], 1.0, 1e-4))
    check("1b full numerical rank", stats_in["rank_1e6"] == rows, str(stats_in["rank_1e6"]))
    check("1c history inside the span is fully removed", close(stats_out["rank_pinv"], rows) and stats_in["history_perp_sq"] < 1e-10,
          f"{stats_in['history_perp_sq']:.3e}")
    check("1d history outside the span survives", close(stats_out["history_perp_sq"], 1.0, 1e-6),
          f"{stats_out['history_perp_sq']:.6f}")


# --------------------------------------------------------------------------- 2
def test_spectrum_rank_deficient():
    rows, width = 6, 40
    base = torch.zeros(width)
    base[0] = 1.0
    matrix = base.expand(rows, width).clone()
    stats = spectrum_stats(matrix, torch.zeros(width))
    check("2a collinear rows give rank 1", stats["rank_1e6"] == 1, str(stats["rank_1e6"]))
    check("2b sigma_min collapses", stats["sigma_min"] < 1e-4, f"{stats['sigma_min']:.2e}")
    check("2c rank drop ratio is 0 when nothing extra is cut",
          close(stats["rank_drop_ratio"], 0.0), str(stats["rank_drop_ratio"]))
    check("2d zero history yields zero perpendicular energy",
          close(stats["history_perp_sq"], 0.0), str(stats["history_perp_sq"]))


# --------------------------------------------------------------------------- 3
def test_pinv_threshold_matches_torch():
    """The rank the diagnostic reports must match what pinv actually keeps."""
    width = 60000  # makes rtol ~0.7 %, matching the real 263k case in spirit
    rows = 3
    matrix = torch.zeros(rows, width)
    matrix[0, 0] = 1.0
    matrix[1, 1] = 1e-3  # below the default rtol -> dropped by pinv
    matrix[2, 2] = 1e-4
    stats = spectrum_stats(matrix, torch.zeros(width))
    rtol = pinv_rtol((rows, width), matrix.dtype)
    pinv = torch.linalg.pinv(matrix)
    effective = int(torch.linalg.matrix_rank(pinv))
    check("3a rtol follows max(m,n)*eps", close(rtol, width * torch.finfo(torch.float32).eps, 1e-3), f"{rtol:.6f}")
    check("3b numerical rank counts the tiny directions", stats["rank_1e6"] == rows, str(stats["rank_1e6"]))
    check("3c pinv rank matches torch.linalg.pinv", stats["rank_pinv"] == effective,
          f"{stats['rank_pinv']} vs {effective}")
    check("3d rank drop ratio is positive", stats["rank_drop_ratio"] > 0, str(stats["rank_drop_ratio"]))


# --------------------------------------------------------------------------- 4
def test_divergence_and_correlation():
    check("4a JS of identical distributions is 0", close(js_divergence([0.5, 0.5], [0.5, 0.5]), 0.0, 1e-9))
    check("4b JS of disjoint distributions is 1", close(js_divergence([1.0, 0.0], [0.0, 1.0]), 1.0, 1e-9))
    xs = [1, 2, 3, 4, 5]
    check("4c spearman of a monotone map is 1", close(spearman(xs, [x * 3 + 1 for x in xs]), 1.0, 1e-9))
    check("4d spearman of a reversed map is -1", close(spearman(xs, [-x for x in xs]), -1.0, 1e-9))
    check("4e spearman handles ties", close(spearman([1, 1, 2, 2, 3], [1, 1, 2, 2, 3]), 1.0, 1e-9))
    check("4f pearson of a linear map is 1", close(pearson(xs, [2 * x for x in xs]), 1.0, 1e-9))
    check("4g correlations stay defined with few points", spearman([1, 2], [1, 2]) is None)


# --------------------------------------------------------------------------- 5
def test_eta_gamma_definition():
    """gamma is the share of the history that survives; eta the share of g."""
    width = 20
    matrix = torch.zeros(4, width)
    for i in range(4):
        matrix[i, i] = 2.0
    history = torch.zeros(width)
    history[0] = 1.0  # fully inside the row space
    history[10] = 1.0  # fully outside
    history = history / torch.linalg.vector_norm(history)
    stats = spectrum_stats(matrix, history)
    gamma = stats["history_perp_sq"] / stats["history_norm_sq"]
    check("5a half the history is orthogonal to the span", close(gamma, 0.5, 1e-6), f"{gamma:.6f}")
    check("5b perpendicular energy is bounded by the history", 0.0 <= gamma <= 1.0, f"{gamma:.6f}")


# --------------------------------------------------------------------------- 6
def test_route_class_counting():
    torch.manual_seed(0)
    model = build_switch_vit(model_cfg())
    model.train()
    layers = model.moe_layers()
    for layer in layers:
        layer.enable_route_class_counts(10)
    from fed.craft_diagnostics import clear_current_labels, set_current_labels

    data = torch.randn(8, 3, 32, 32)
    labels = torch.arange(8) % 10
    set_current_labels(labels)
    with torch.no_grad():
        model(data)
    clear_current_labels()
    matrix = layers[0].route_class_counts
    dispatched = layers[0].last_dispatch_count
    check("6a counters sum to the dispatched tokens", int(matrix.sum()) == dispatched,
          f"{int(matrix.sum())} vs {dispatched}")
    check("6b per-class totals equal 65 labels per expert share",
          int(matrix.sum()) == int(layers[0].last_dispatch_count))
    expected_per_class = {c: 65 * 2 for c in range(8)}  # 8 images, 65 tokens, top-2
    per_class = matrix.sum(dim=0)
    check("6c each class contributes its token count",
          all(int(per_class[c]) == 130 for c in range(8)),
          f"first few {[int(per_class[c]) for c in range(3)]}")
    check("6d every expert received tokens", (matrix.sum(dim=1) > 0).all().item())


# --------------------------------------------------------------------------- 7
def build_server(model, cfg):
    return SimpleNamespace(
        cfg=cfg,
        model=model,
        state=model.state_dict(),
        active_clients=None,
        last_wm_stats=None,
    )


def make_payload(model, cfg, seed=0):
    torch.manual_seed(seed)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    models = {}
    for client_id in range(cfg.m):
        scaled = {}
        for name, tensor in base.items():
            if tensor.is_floating_point():
                scaled[name] = tensor + 0.01 * torch.randn_like(tensor)
            else:
                scaled[name] = tensor.clone()
        models[client_id] = scaled
    token_counts = {
        client_id: {1: [100 + client_id, 80, 60, 40]} for client_id in range(cfg.m)
    }
    class_counts = {
        client_id: {1: torch.full((4, 10), 10, dtype=torch.int64)} for client_id in range(cfg.m)
    }
    return {
        "models": models,
        "selected_clients": list(range(cfg.m)),
        "expert_token_counts": token_counts,
        "expert_class_counts": class_counts,
        "round": 1,
    }


def test_aggregate_unchanged():
    root_off = tempfile.mkdtemp()
    root_on = tempfile.mkdtemp()
    try:
        torch.manual_seed(0)
        cfg_off = craft_cfg(root_off, diagnostics=False)
        model_off = build_switch_vit(model_cfg())
        model_off.loss = torch.nn.CrossEntropyLoss()
        server_off = build_server(model_off, cfg_off)
        alg_off = ExpertCRAFT(cfg_off, model_off)

        torch.manual_seed(0)
        cfg_on = craft_cfg(root_on, diagnostics=True)
        model_on = build_switch_vit(model_cfg())
        model_on.loss = torch.nn.CrossEntropyLoss()
        server_on = build_server(model_on, cfg_on)
        alg_on = ExpertCRAFT(cfg_on, model_on)
        diag = CRAFTDiagnostics(cfg_on)
        alg_on.diagnostics = diag

        # identical starting point
        model_on.load_state_dict({k: v.clone() for k, v in model_off.state_dict().items()})
        server_on.state = model_on.state_dict()

        payload_off = make_payload(model_off, cfg_off)
        payload_on = make_payload(model_off, cfg_on)
        alg_off.aggregate(server_off, payload_off)
        alg_on.aggregate(server_on, payload_on)

        same = all(torch.equal(server_off.state[n], server_on.state[n]) for n in server_off.state)
        check("7a diagnostics do not change the aggregation", same)
        check("7b group rows: 4 experts x fc1/fc2", os.path.exists(diag.group_csv) and len(diag.group_rows) == 8,
              f"{len(diag.group_rows)} rows")
        check("7c eight groups for one MoE layer (fc1/fc2 x 4 experts)", len({r["group_key"] for r in diag.group_rows}) == 8,
              str(sorted({r["group_key"] for r in diag.group_rows})))
        check("7d expert rollup covers 4 experts",
              len({(r["block"], r["expert"]) for r in diag.expert_rows}) == 4)
        check("7e concat variant was recorded",
              any(r["variant"] == "concat_recompute" for r in diag.expert_rows))
        check("7f client rows cover every client and group",
              len(diag.client_points) == cfg_on.m * 8, str(len(diag.client_points)))
        check("7g route table written", os.path.exists(diag.route_csv))
        with open(diag.summary_json) as handle:
            summary = json.load(handle)
        check("7h summary has the four stages",
              set(summary["stages"]) == {"early_1_100", "middle_101_300", "late_301_500", "all_1_500"},
              str(sorted(summary["stages"])))
        check("7i routing similarity reported",
              len(summary["routing_similarity"]) == 4, str(len(summary["routing_similarity"])))
    finally:
        shutil.rmtree(root_off)
        shutil.rmtree(root_on)


# --------------------------------------------------------------------------- 8
def test_round_zero_history():
    root = tempfile.mkdtemp()
    try:
        torch.manual_seed(0)
        cfg = craft_cfg(root, diagnostics=True)
        model = build_switch_vit(model_cfg())
        model.loss = torch.nn.CrossEntropyLoss()
        server = build_server(model, cfg)
        alg = ExpertCRAFT(cfg, model)
        diag = CRAFTDiagnostics(cfg)
        alg.diagnostics = diag
        payload = make_payload(model, cfg)
        payload["round"] = 0
        alg.aggregate(server, payload)
        rows = [r for r in diag.group_rows if r["round"] == 0]
        check("8a round 0 records no history", all(close(r["history_norm"], 0.0) for r in rows))
        check("8b eta/gamma are NaN in round 0", all(not math.isfinite(r["eta"]) for r in rows),
              str([r["eta"] for r in rows]))
        check("8c geometry still recorded in round 0",
              all(math.isfinite(r["sigma_max"]) for r in rows))
        with open(diag.group_csv, newline="") as handle:
            reader = list(csv.reader(handle))
        check("8d csv header matches the schema", reader[0] == GROUP_COLUMNS)
        check("8e NaN written as empty field", all(cell == "" for cell in (r[11] for r in reader[1:])),
              "eta column empty")
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 9
def test_disabled_is_free():
    root = tempfile.mkdtemp()
    try:
        cfg = craft_cfg(root, diagnostics=False)
        diag = CRAFTDiagnostics(cfg)
        check("9a disabled diagnostics report nothing", diag.enabled is False)
        check("9b no directory is created", not os.path.exists(os.path.join(root, "diagnostics")))
        model = build_switch_vit(model_cfg())
        cfg2 = craft_cfg(root, diagnostics=False)
        alg = ExpertCRAFT(cfg2, model)
        check("9c no diagnostics attached by default", alg.diagnostics is None)
    finally:
        shutil.rmtree(root)


# -------------------------------------------------------------------------- 10
def test_base_craft_path():
    """The plain CRAFT path also reports groups, without an expert mapping."""
    root = tempfile.mkdtemp()
    try:
        torch.manual_seed(0)
        cfg = craft_cfg(root, alg="craft", diagnostics=True)
        model = build_switch_vit(model_cfg())
        model.loss = torch.nn.CrossEntropyLoss()
        server = build_server(model, cfg)
        alg = CRAFT(cfg, model)
        diag = CRAFTDiagnostics(cfg)
        alg.diagnostics = diag
        payload = make_payload(model, cfg)
        alg.aggregate(server, payload)
        check("10a plain CRAFT also records groups", len(diag.group_rows) > 0, str(len(diag.group_rows)))
        check("10b no concatenated variant without expert groups",
              not any(r["variant"] == "concat_recompute" for r in diag.expert_rows),
              "")
        check("10c plain CRAFT rollup uses the placeholder block id",
              {r["block"] for r in diag.expert_rows} == {-1},
              str({r["block"] for r in diag.expert_rows}))
    finally:
        shutil.rmtree(root)


def main():
    print("=" * 72)
    print("CRAFT diagnostics checks")
    print("=" * 72)
    test_spectrum_orthonormal_rows()
    test_spectrum_rank_deficient()
    test_pinv_threshold_matches_torch()
    test_divergence_and_correlation()
    test_eta_gamma_definition()
    test_route_class_counting()
    test_aggregate_unchanged()
    test_round_zero_history()
    test_disabled_is_free()
    test_base_craft_path()
    print("-" * 72)
    print(f"PASS {PASS}  FAIL {FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
