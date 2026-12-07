"""Implementation checks for the federated weight-matching aggregator.

Three checks, in the order required by the task:

``test1_synthetic_recovery``
    Build a model, build a copy whose experts and expert-internal hidden units are
    renumbered by *known* permutations, and verify that the matcher recovers those
    permutations exactly and reproduces the reference MoE tensors.

``test2_real_upload``
    Take a **real** client upload produced by an actual FedAvg round, renumber it
    with known permutations, and compare logits in ``eval()`` mode (real top-2
    routing).  A wrong expert direction, a wrong router axis or a wrong
    down-projection axis all show up here as a large error.  Also reports the
    alignment actually found for the unmodified upload.

``test3_identity_equivalence``
    Force every permutation to the identity and check that the aggregated state is
    bit-identical to the plain FedAvg aggregation on the same dump.

Usage::

    python tools/wm_selftest.py --dump <dir_res>/dumps/round_1.pt --out <json>
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.fedavg_wm import FedAvgWM  # noqa: E402
from fed.moe_nets import ViTMoE  # noqa: E402
from fed.server import Server  # noqa: E402
from fed.wm import (align_client_state, expert_keys, moe_prefixes,  # noqa: E402
                    num_experts)

MODEL_KWARGS = dict(
    num_classes=10,
    image_size=32,
    patch_size=4,
    embedding_dim=192,
    num_heads=12,
    num_layers=6,
    hidden_dim=768,
    hidden_dim_expert=768,
    num_experts=4,
    top_k=2,
    dense_softmax=False,
    moe_layer_index=0,
)


def build_model(seed=0):
    torch.manual_seed(seed)
    return ViTMoE(**MODEL_KWARGS).eval()


def permute_state(state, prefixes, expert_perms, hidden_perms):
    """Return a copy of ``state`` renumbered by the given permutations.

    Same convention as ``fed.wm``: ``perm[slot] = source_index``.
    """
    out = {k: v.detach().clone() for k, v in state.items()}
    for prefix in prefixes:
        n_experts = num_experts(state, prefix)
        sigma = expert_perms[prefix]
        out[f"{prefix}.gate.weight"] = state[f"{prefix}.gate.weight"].index_select(
            0, torch.as_tensor(sigma)
        )
        out[f"{prefix}.gate.bias"] = state[f"{prefix}.gate.bias"].index_select(
            0, torch.as_tensor(sigma)
        )
        for slot in range(n_experts):
            src = int(sigma[slot])
            dst_keys, src_keys = expert_keys(prefix, slot), expert_keys(prefix, src)
            pi = torch.as_tensor(hidden_perms[prefix][slot])
            out[dst_keys[0]] = state[src_keys[0]].index_select(0, pi)
            out[dst_keys[1]] = state[src_keys[1]].index_select(0, pi)
            out[dst_keys[2]] = state[src_keys[2]].index_select(1, pi)
            out[dst_keys[3]] = state[src_keys[3]].clone()
    return out


def logits_of(state, seed=0, batch=8):
    torch.manual_seed(seed)
    x = torch.randn(batch, 3, 32, 32)
    model = build_model(seed=seed)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return model(x).clone()


def logit_diff(state_a, state_b, seed=0):
    la, lb = logits_of(state_a, seed), logits_of(state_b, seed)
    return float((la - lb).abs().max()), float(la.abs().max())


def test1_synthetic_recovery():
    rng = np.random.default_rng(0)
    state_a = {k: v.detach().clone() for k, v in build_model().state_dict().items()}
    prefixes = moe_prefixes(state_a)

    expert_perms, hidden_perms = {}, {}
    for prefix in prefixes:
        n = num_experts(state_a, prefix)
        expert_perms[prefix] = rng.permutation(n)
        hidden_perms[prefix] = [
            rng.permutation(state_a[expert_keys(prefix, e)[0]].shape[0]) for e in range(n)
        ]

    state_b = permute_state(state_a, prefixes, expert_perms, hidden_perms)
    diff_permute, _ = logit_diff(state_a, state_b)

    aligned, stats_full = align_client_state(
        state_a, state_b, prefixes, mode="match", keep_perms=True
    )
    max_tensor_err = 0.0
    for prefix in prefixes:
        for slot in range(num_experts(state_a, prefix)):
            for key in expert_keys(prefix, slot):
                max_tensor_err = max(max_tensor_err, float((aligned[key] - state_a[key]).abs().max()))
        for key in (f"{prefix}.gate.weight", f"{prefix}.gate.bias"):
            max_tensor_err = max(max_tensor_err, float((aligned[key] - state_a[key]).abs().max()))

    perms_match = True
    for prefix in prefixes:
        inv = np.argsort(expert_perms[prefix])
        if not np.array_equal(stats_full["perms"][prefix]["experts"], inv):
            perms_match = False
        for slot in range(num_experts(state_a, prefix)):
            # the client expert that lands in this ref slot is `inv[slot]`, so the
            # hidden shuffle that was applied inside it is hidden_perms[inv[slot]]
            client_slot = int(inv[slot])
            want_h = np.argsort(hidden_perms[prefix][client_slot])
            if not np.array_equal(stats_full["perms"][prefix]["hidden"][slot], want_h):
                perms_match = False

    state_aligned = {k: v.detach().clone() for k, v in state_b.items()}
    state_aligned.update({k: v.detach().clone() for k, v in aligned.items()})
    diff_aligned, _ = logit_diff(state_a, state_aligned)

    return {
        "name": "test1_synthetic_recovery",
        "PASS": bool(
            diff_permute < 1e-4 and max_tensor_err < 1e-6 and perms_match and diff_aligned < 1e-4
        ),
        "applied_expert_perm": {p: expert_perms[p].tolist() for p in prefixes},
        "logit_max_abs_diff_original_vs_permuted": diff_permute,
        "logit_max_abs_diff_original_vs_aligned": diff_aligned,
        "max_moe_tensor_err_after_alignment": max_tensor_err,
        "permutations_recovered_exactly": bool(perms_match),
        "expert_perm_nonidentity_pct": 100.0
        * stats_full["expert_perm_nonidentity"]
        / max(stats_full["expert_perm_total"], 1),
        "hidden_unit_moved_pct": 100.0
        * stats_full["hidden_unit_moved"]
        / max(stats_full["hidden_unit_total"], 1),
    }


def test2_real_upload(dump):
    prefixes = moe_prefixes(dump["global"])
    client_ids = sorted(dump["clients"])
    cid = max(client_ids, key=lambda c: dump["rho"].get(c, 0.0))
    state_ref, state_cli = dump["global"], dump["clients"][cid]

    # (a) real upload: does the alignment keep the function intact?  (axis check)
    aligned_real, stats_real = align_client_state(
        state_ref, state_cli, prefixes, mode="match", keep_perms=True
    )
    state_real_aligned = {k: v for k, v in state_cli.items()}
    state_real_aligned.update(aligned_real)
    diff_real_aligned, max_logits = logit_diff(state_cli, state_real_aligned, seed=1)
    perm_real = stats_real["perms"][prefixes[0]]["experts"]

    # (b) renumber the real upload with known permutations
    rng = np.random.default_rng(1)
    sigma = rng.permutation(num_experts(state_ref, prefixes[0]))
    expert_perms = {p: sigma for p in prefixes}
    hidden_perms = {}
    for p in prefixes:
        hidden_perms[p] = []
        for e in range(num_experts(state_ref, p)):
            h = state_ref[expert_keys(p, e)[0]].shape[0]
            hidden_perms[p].append(rng.permutation(h))
    state_shuffled = permute_state(state_cli, prefixes, expert_perms, hidden_perms)
    diff_permute, _ = logit_diff(state_cli, state_shuffled, seed=2)

    # (c) aligning the shuffled upload must compose with the shuffle:
    #     perm_shuffled[j] = inv_sigma[perm_real[j]]
    _, stats_shuffled = align_client_state(
        state_ref, state_shuffled, prefixes, mode="match", keep_perms=True
    )
    perm_shuffled = stats_shuffled["perms"][prefixes[0]]["experts"]
    expected = np.argsort(sigma)[perm_real]
    perms_ok = np.array_equal(perm_shuffled, expected)

    # (d) the aligned shuffled upload must also stay function preserving
    aligned_shuf, _ = align_client_state(state_ref, state_shuffled, prefixes, mode="match")
    state_shuf_aligned = {k: v for k, v in state_shuffled.items()}
    state_shuf_aligned.update(aligned_shuf)
    diff_shuf_aligned, _ = logit_diff(state_shuffled, state_shuf_aligned, seed=3)

    return {
        "name": "test2_real_upload",
        "PASS": bool(
            diff_permute < 1e-4 and diff_real_aligned < 1e-4 and diff_shuf_aligned < 1e-4 and perms_ok
        ),
        "round": int(dump["round"]),
        "client_id": int(cid),
        "rho_of_client": float(dump["rho"].get(cid, 0.0)),
        "max_logits_abs": max_logits,
        "logit_max_abs_diff_permute_only": diff_permute,
        "logit_max_abs_diff_real_upload_vs_aligned": diff_real_aligned,
        "logit_max_abs_diff_shuffled_vs_aligned": diff_shuf_aligned,
        "expert_perm_composition_ok": bool(perms_ok),
        "real_upload_expert_perm": perm_real.tolist(),
        "real_upload_expert_nonidentity_pct": 100.0
        * stats_real["expert_perm_nonidentity"]
        / max(stats_real["expert_perm_total"], 1),
        "real_upload_hidden_unit_moved_pct": 100.0
        * stats_real["hidden_unit_moved"]
        / max(stats_real["hidden_unit_total"], 1),
    }


def _fake_server(dump, model, mode):
    cfg = SimpleNamespace(rho=dump["rho"], server_lr=dump["server_lr"], wm_mode=mode, alg="wmed")
    state = {k: v.detach().clone() for k, v in dump["global"].items()}
    return SimpleNamespace(cfg=cfg, state=state, model=model)


def test3_identity_equivalence(dump):
    model = build_model()
    res_clients = {
        "selected_clients": list(dump["selected"]),
        "models": {cid: dict(st) for cid, st in dump["clients"].items()},
    }

    server_fedavg = _fake_server(dump, copy.deepcopy(model), "identity")
    Server._aggregate_fedavg(server_fedavg, res_clients)
    fedavg_state = server_fedavg.state

    server_wm = _fake_server(dump, copy.deepcopy(model), "identity")
    wm_alg = FedAvgWM(server_wm.cfg, server_wm.model)
    wm_alg.mode = "identity"
    wm_alg.aggregate(server_wm, res_clients)
    identity_state = server_wm.state

    max_diff = max(
        float((fedavg_state[k] - identity_state[k]).abs().max())
        for k in fedavg_state
        if fedavg_state[k].is_floating_point()
    )
    return {
        "name": "test3_identity_equivalence",
        "PASS": bool(max_diff == 0.0),
        "max_abs_state_diff_identity_vs_fedavg": max_diff,
        "n_tensors": len(fedavg_state),
        "server_lr": dump["server_lr"],
        "n_clients": len(dump["selected"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    dump = torch.load(args.dump, map_location="cpu", weights_only=False)
    results = [test1_synthetic_recovery(), test2_real_upload(dump), test3_identity_equivalence(dump)]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"dump": args.dump, "tests": results}, f, indent=2)
    for r in results:
        print(f"{r['name']}: {'PASS' if r['PASS'] else 'FAIL'}", flush=True)
        for k, v in r.items():
            if k in {"name", "PASS"} or isinstance(v, (list, dict)):
                continue
            print(f"    {k} = {v}", flush=True)
    print(f"\nwrote {args.out}", flush=True)
    if not all(r["PASS"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
