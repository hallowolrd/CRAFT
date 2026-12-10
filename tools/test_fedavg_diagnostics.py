"""Checks for the read-only FedAvg update diagnostics.

Run from the repository root::

    PYTHONPATH=. python tools/test_fedavg_diagnostics.py

Every case builds a synthetic ``res_clients`` payload from a real SwitchViT
state dict, so no GPU and no CIFAR-10 download are needed.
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

from fed.fedavg_diagnostics import (
    CLIENT_COLUMNS,
    GLOBAL_COLUMNS,
    FedAvgDiagnostics,
    build_param_groups,
    parse_diag_rounds,
)
from fed.server import Server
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


def model_cfg(dim=8, depth=2, mlp_ratio=2.0, moe_layers=(1,), num_classes=10):
    return SimpleNamespace(
        num_classes=num_classes,
        input_size=32,
        patch_size=4,
        in_chans=3,
        dim=dim,
        depth=depth,
        num_heads=2,
        mlp_ratio=mlp_ratio,
        num_experts=4,
        top_k=2,
        moe_layers=list(moe_layers),
        ignore_head=False,
    )


def build_model(dim=8, depth=2, mlp_ratio=2.0, moe_layers=(1,), seed=0):
    torch.manual_seed(seed)
    return build_switch_vit(model_cfg(dim, depth, mlp_ratio, moe_layers))


def diag_cfg(root, rounds="0", server_lr=1.0, rho=None):
    return SimpleNamespace(
        alg="fedavg",
        dir_res=root,
        fedavg_diagnostics=True,
        fedavg_diag_rounds=rounds,
        server_lr=server_lr,
        m=1000,
        T=1,
        frac=100,
        seed=77,
        dir_alpha=0.1,
        data_protocol="cifar10_official",
        rho=rho if rho is not None else [1.0 / 1000] * 1000,
    )


def payload(state, updates, sample_counts, token_counts=None, round_t=0):
    """Build ``res_clients`` from ``{client: {name: delta}}`` update dicts."""
    models = {}
    for client_id, deltas in updates.items():
        models[client_id] = {
            name: (state[name] + deltas.get(name, torch.zeros_like(state[name])))
            for name in state
        }
    res = {
        "models": models,
        "selected_clients": sorted(updates),
        "sample_counts": {c: int(n) for c, n in sample_counts.items()},
        "round": int(round_t),
    }
    if token_counts is not None:
        res["expert_token_counts"] = token_counts
    return res


def uniform_delta(state, value, only=None, per_group_norm=False):
    """Same update direction on every tensor (or only on ``only`` names)."""
    deltas = {}
    for name, tensor in state.items():
        if not tensor.is_floating_point():
            continue
        if only is not None and name not in only:
            continue
        deltas[name] = torch.full_like(tensor, float(value))
    return deltas


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def find_row(rows, **kwargs):
    for row in rows:
        if all(str(row[k]) == str(v) for k, v in kwargs.items()):
            return row
    raise KeyError(f"no row matching {kwargs}")


# --------------------------------------------------------------------------- 1
def test_param_groups():
    model = build_model(dim=16, depth=6, mlp_ratio=1.0, moe_layers=(1, 3, 5))
    state = model.state_dict()
    groups = build_param_groups(state)

    kinds = [g.kind for g in groups]
    routers = [g.name for g in groups if g.kind == "router"]
    experts = [g.name for g in groups if g.kind == "expert"]
    check("1a group count is 16", len(groups) == 16, f"got {len(groups)}")
    check("1b one shared backbone", kinds.count("shared") == 1)
    check("1c three router groups", kinds.count("router") == 3, str(routers))
    check("1d twelve expert groups", kinds.count("expert") == 12, str(experts[:3]) + " ...")
    check(
        "1e router groups are blocks 2/4/6",
        routers == ["Router_Block2", "Router_Block4", "Router_Block6"],
        str(routers),
    )
    check(
        "1f expert groups cover 3 blocks x 4 experts",
        experts == [f"Expert_Block{b}_E{e}" for b in (2, 4, 6) for e in range(4)],
        "first/last " + experts[0] + " / " + experts[-1],
    )

    assigned = [name for g in groups for name in g.tensors]
    floating = [n for n, t in state.items() if t.is_floating_point()]
    check("1g no duplicate assignment", len(assigned) == len(set(assigned)))
    check("1h no parameter left out", set(assigned) == set(floating))
    total_group = sum(state[n].numel() for n in assigned)
    total_model = sum(t.numel() for t in state.values() if t.is_floating_point())
    check("1i parameter count preserved", total_group == total_model, f"{total_group:,}")
    check(
        "1j expert tensors are fc1/fc2 only",
        all(
            torch.is_tensor(state[n]) and ("fc1" in n or "fc2" in n)
            for g in groups
            if g.kind == "expert"
            for n in g.tensors
        ),
    )
    check("1k parse_diag_rounds", parse_diag_rounds("0,1, 25 ,50") == {0, 1, 25, 50})


# --------------------------------------------------------------------------- 2
def test_retention_aligned():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = model.state_dict()
        delta = uniform_delta(state, 0.01)
        updates = {0: delta, 1: delta, 2: delta}
        res = payload(state, updates, {0: 10, 1: 20, 2: 30})
        diag = FedAvgDiagnostics(diag_cfg(root), state)
        diag.record(0, state, res)

        rows = read_csv(diag.global_csv)
        shared = find_row(rows, round=0, group_name="Shared_Backbone")
        check("2a retention ~ 1 for aligned clients", close(shared["retention_ratio"], 1.0, 1e-4),
              shared["retention_ratio"])
        check("2b pairwise cosine ~ 1", close(shared["pairwise_cosine_mean"], 1.0, 1e-4),
              shared["pairwise_cosine_mean"])
        check("2c opposition rate ~ 0", close(shared["opposition_rate"], 0.0, 1e-6),
              shared["opposition_rate"])
        check("2d no zero-norm client dropped", shared["nonzero_update_clients"] == "3")
        check("2e energy share sums to 1",
              close(sum(float(r["update_energy_share"]) for r in rows), 1.0, 1e-4))
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 3
def test_cancellation():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = model.state_dict()
        plus = uniform_delta(state, 0.02)
        minus = uniform_delta(state, -0.02)
        res = payload(state, {0: plus, 1: minus}, {0: 25, 1: 25})
        diag = FedAvgDiagnostics(diag_cfg(root), state)
        diag.record(0, state, res)
        shared = find_row(read_csv(diag.global_csv), round=0, group_name="Shared_Backbone")
        check("3a aggregated norm ~ 0", close(shared["aggregated_update_norm"], 0.0, 1e-5),
              shared["aggregated_update_norm"])
        check("3b retention ~ 0", close(shared["retention_ratio"], 0.0, 1e-5),
              shared["retention_ratio"])
        check("3c pairwise cosine ~ -1", close(shared["pairwise_cosine_mean"], -1.0, 1e-4),
              shared["pairwise_cosine_mean"])
        opp = shared["opposition_rate"]
        check("3d opposition stays a valid rate", opp == "" or 0.0 <= float(opp) <= 1.0, opp)

        # Identical uploads: every delta is exactly zero, so the aggregate is zero
        # as well and the direction-dependent metrics must degrade to empty.
        root2 = tempfile.mkdtemp()
        res_zero = payload(state, {0: {}, 1: {}}, {0: 10, 1: 10})
        diag_zero = FedAvgDiagnostics(diag_cfg(root2), state)
        diag_zero.record(0, state, res_zero)
        zero_shared = find_row(read_csv(diag_zero.global_csv), group_name="Shared_Backbone")
        check("3e zero updates -> empty cosine/opposition",
              zero_shared["pairwise_cosine_mean"] == ""
              and zero_shared["opposition_rate"] == ""
              and zero_shared["nonzero_update_clients"] == "0",
              f"{zero_shared['pairwise_cosine_mean']}/{zero_shared['opposition_rate']}")
        shutil.rmtree(root2)
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 4
def test_sample_weighting():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = model.state_dict()
        d0 = uniform_delta(state, 0.010)
        d1 = uniform_delta(state, 0.030)
        d2 = uniform_delta(state, 0.090)
        # 0.1 / 0.3 / 0.6 over 10 / 30 / 60 samples
        res = payload(state, {0: d0, 1: d1, 2: d2}, {0: 10, 1: 30, 2: 60})
        diag = FedAvgDiagnostics(diag_cfg(root), state)
        diag.record(0, state, res)
        rows = read_csv(diag.global_csv)
        shared = find_row(rows, round=0, group_name="Shared_Backbone")

        names = [g for g in diag.groups if g.name == "Shared_Backbone"][0].tensors
        expected = torch.zeros(1)
        parts = []
        for name in names:
            parts.append((0.1 * d0[name] + 0.3 * d1[name] + 0.6 * d2[name]).reshape(-1))
        expected = torch.linalg.vector_norm(torch.cat(parts)).item()
        check("4a aggregated norm uses sample weights",
              close(shared["aggregated_update_norm"], expected, 1e-4),
              f"{shared['aggregated_update_norm']} vs {expected:.6f}")
        local_mean = 0.1 * 0.010 * math.sqrt(sum(state[n].numel() for n in names))
        local_mean += 0.3 * 0.030 * math.sqrt(sum(state[n].numel() for n in names))
        local_mean += 0.6 * 0.090 * math.sqrt(sum(state[n].numel() for n in names))
        check("4b mean local norm is weighted",
              close(shared["mean_local_update_norm"], local_mean, 1e-4))

        client_rows = read_csv(diag.client_csv)
        weights = {r["client_id"]: float(r["sample_weight"]) for r in client_rows
                   if r["group_name"] == "Shared_Backbone"}
        check("4c client weights are 0.1/0.3/0.6",
              close(weights["0"], 0.1) and close(weights["1"], 0.3) and close(weights["2"], 0.6),
              str(weights))
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 5
def test_pairwise_cosine():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = model.state_dict()
        names = [g for g in build_param_groups(state) if g.kind == "shared"][0].tensors

        def one_hot_delta(axis, scale=0.01):
            """Delta with a single non-zero scalar per tensor at ``axis``."""
            deltas = {}
            for name in names:
                vec = torch.zeros_like(state[name]).reshape(-1)
                vec[axis % vec.numel()] = scale
                deltas[name] = vec.reshape(state[name].shape)
            return deltas

        # u1 == u2 == e0, u3 == e1  ->  cosines 1, 0, 0  ->  mean 1/3
        res = payload(
            state,
            {0: one_hot_delta(0), 1: one_hot_delta(0), 2: one_hot_delta(1)},
            {0: 10, 1: 10, 2: 10},
        )
        diag = FedAvgDiagnostics(diag_cfg(root), state)
        diag.record(0, state, res)
        shared = find_row(read_csv(diag.global_csv), round=0, group_name="Shared_Backbone")
        check("5a orthogonal/identical mix -> 1/3",
              close(shared["pairwise_cosine_mean"], 1.0 / 3.0, 1e-4),
              shared["pairwise_cosine_mean"])

        # equal weights and two clients -> mean of the single pair
        root2 = tempfile.mkdtemp()
        res = payload(state, {0: one_hot_delta(0), 1: one_hot_delta(0)}, {0: 7, 1: 7})
        diag2 = FedAvgDiagnostics(diag_cfg(root2), state)
        diag2.record(0, state, res)
        shared2 = find_row(read_csv(diag2.global_csv), round=0, group_name="Shared_Backbone")
        check("5b identical pair -> 1", close(shared2["pairwise_cosine_mean"], 1.0, 1e-4),
              shared2["pairwise_cosine_mean"])
        shutil.rmtree(root2)
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 6
def test_expert_activation_stats():
    root = tempfile.mkdtemp()
    try:
        model = build_model(moe_layers=(1,))
        state = model.state_dict()
        # state-dict block index 1 -> model block 2, four experts
        tokens = {
            0: {1: [400, 100, 0, 0]},
            1: {1: [200, 200, 0, 0]},
            2: {1: [0, 0, 300, 0]},
        }
        res = payload(state, {0: uniform_delta(state, 0.01),
                              1: uniform_delta(state, 0.01),
                              2: uniform_delta(state, 0.01)},
                      {0: 10, 1: 20, 2: 30}, token_counts=tokens)
        diag = FedAvgDiagnostics(diag_cfg(root), state)
        diag.record(0, state, res)

        rows = read_csv(diag.global_csv)
        e0 = find_row(rows, round=0, group_name="Expert_Block2_E0")
        e2 = find_row(rows, round=0, group_name="Expert_Block2_E2")
        e3 = find_row(rows, round=0, group_name="Expert_Block2_E3")

        check("6a total tokens pooled", e0["total_tokens"] == "600", e0["total_tokens"])
        check("6b clients using expert 0", e0["clients_using"] == "2", e0["clients_using"])
        check("6c active sample weight 0.1+0.2/0.6",
              close(e0["active_sample_weight"], 0.5, 1e-6), e0["active_sample_weight"])
        p = [1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0]
        q = [400 / 600, 200 / 600, 0.0]
        tv = 0.5 * sum(abs(a - b) for a, b in zip(p, q))
        check("6d TV distance", close(e0["activation_tv_distance"], tv, 1e-6),
              f"{e0['activation_tv_distance']} vs {tv:.6f}")
        n_eff = 1.0 / sum(v * v for v in q)
        check("6e effective active clients", close(e0["effective_active_clients"], n_eff, 1e-6),
              f"{e0['effective_active_clients']} vs {n_eff:.4f}")
        check("6f expert 2 active client count", e2["clients_using"] == "1")
        check("6g inactive clients with nonzero update",
              e0["inactive_clients_with_nonzero_update"] == "1",
              e0["inactive_clients_with_nonzero_update"])
        check("6h unused expert 3 has no tokens", e3["total_tokens"] == "0")

        client_rows = read_csv(diag.client_csv)
        row = find_row(client_rows, round=0, client_id=0, group_name="Expert_Block2_E0")
        check("6i per-client token count", row["token_count"] == "400", row["token_count"])
        check("6j per-client activation frequency",
              close(row["client_activation_frequency"], 400 / 600, 1e-6),
              row["client_activation_frequency"])
        shared_row = find_row(client_rows, round=0, client_id=0, group_name="Shared_Backbone")
        check("6k non-expert rows leave expert fields empty",
              shared_row["token_count"] == "" and shared_row["client_activation_frequency"] == "")
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 7
def test_zero_activation():
    root = tempfile.mkdtemp()
    try:
        model = build_model(moe_layers=(1,))
        state = model.state_dict()
        tokens = {0: {1: [0, 0, 0, 0]}, 1: {1: [0, 0, 0, 0]}}
        res = payload(state, {0: uniform_delta(state, 0.01), 1: uniform_delta(state, 0.01)},
                      {0: 10, 1: 20}, token_counts=tokens)
        diag = FedAvgDiagnostics(diag_cfg(root), state)
        diag.record(0, state, res)
        rows = read_csv(diag.global_csv)
        e0 = find_row(rows, round=0, group_name="Expert_Block2_E0")
        check("7a no crash with zero activation", e0["total_tokens"] == "0")
        check("7b TV/effective left empty",
              e0["activation_tv_distance"] == "" and e0["effective_active_clients"] == "")
        check("7c shared group still finite",
              math.isfinite(float(find_row(rows, group_name="Shared_Backbone")["retention_ratio"])))

        with open(diag.summary_json) as handle:
            summary = json.load(handle)
        expert = summary["by_group"]["Expert_Block2_E0"]
        check("7d summary keeps NaN as null",
              expert["mean_activation_tv_distance"] is None,
              str(expert["mean_activation_tv_distance"]))
        check("7e summary lists 6 groups for the small model",
              summary["num_param_groups"] == 6, str(summary["num_param_groups"]))
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 8
def build_server(model, cfg, diagnostics):
    server = object.__new__(Server)
    server.cfg = cfg
    server.model = model
    server.state = model.state_dict()
    server.algorithm = None
    server.active_clients = None
    server.last_wm_stats = None
    server.diagnostics = diagnostics
    return server


def test_aggregate_unchanged():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        deltas = {0: uniform_delta(state, 0.01), 1: uniform_delta(state, -0.004)}
        res = payload(state, deltas, {0: 11, 1: 29})
        # cfg.rho must describe the *same* sample counts as the diagnostics,
        # otherwise the two weightings differ by construction.
        rho = [0.0] * 1000
        rho[0], rho[1] = 11.0 / 40.0, 29.0 / 40.0

        cfg_off = diag_cfg(root, rho=rho)
        cfg_off.fedavg_diagnostics = False
        server_off = build_server(build_model(), cfg_off, None)
        server_off.model.load_state_dict(state)
        server_off.state = server_off.model.state_dict()

        diag = FedAvgDiagnostics(diag_cfg(root, rho=rho), state)
        server_on = build_server(build_model(), diag_cfg(root, rho=rho), diag)
        server_on.model.load_state_dict(state)
        server_on.state = server_on.model.state_dict()

        uploads_before = {c: {n: t.clone() for n, t in m.items()}
                          for c, m in res["models"].items()}
        global_before = {n: t.clone() for n, t in server_on.state.items()}

        server_off.aggregate(res)
        server_on.aggregate(res)

        same = all(torch.equal(server_off.state[n], server_on.state[n]) for n in server_off.state)
        check("8a diagnostics do not change the aggregated model", same)
        uploads_same = all(
            torch.equal(uploads_before[c][n], res["models"][c][n])
            for c in uploads_before
            for n in uploads_before[c]
        )
        check("8b diagnostics do not touch client uploads", uploads_same)

        # With server_lr=1 the applied global step must equal the diagnostic
        # aggregate over the 16 groups.
        applied = torch.cat(
            [(server_on.state[n] - global_before[n]).reshape(-1) for n in sorted(state)]
        ).float()
        applied_norm = torch.linalg.vector_norm(applied).item()
        rows = read_csv(diag.global_csv)
        diag_norm = math.sqrt(sum(float(r["aggregated_update_norm"]) ** 2 for r in rows))
        check("8c applied step matches the diagnostic aggregate",
              close(applied_norm, diag_norm, 1e-4), f"{applied_norm:.6f} vs {diag_norm:.6f}")
    finally:
        shutil.rmtree(root)


# --------------------------------------------------------------------------- 9
def test_disabled_is_free():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = model.state_dict()
        cfg = diag_cfg(root)
        cfg.fedavg_diagnostics = False
        diag = FedAvgDiagnostics(cfg, state)
        res = payload(state, {0: uniform_delta(state, 0.01)}, {0: 10})
        check("9a disabled diagnostics record nothing", diag.record(0, state, res) is False)
        check("9b no diagnostics directory is created",
              not os.path.exists(os.path.join(root, "diagnostics")))
        check("9c group list stays empty", diag.groups == [])

        cfg2 = diag_cfg(root, rounds="5,10")
        diag2 = FedAvgDiagnostics(cfg2, state)
        check("9d rounds outside the list are skipped",
              diag2.record(0, state, res) is False)
        check("9e rounds inside the list run", diag2.record(10, state, res) is True)
        check("9f a round is never recorded twice", diag2.record(10, state, res) is False)
    finally:
        shutil.rmtree(root)


# -------------------------------------------------------------------------- 10
def test_headers_and_summary():
    root = tempfile.mkdtemp()
    try:
        model = build_model()
        state = model.state_dict()
        diag = FedAvgDiagnostics(diag_cfg(root, rounds="0,1"), state)
        diag.record(0, state, payload(state, {0: uniform_delta(state, 0.01)}, {0: 10}, round_t=0))
        diag.record(1, state, payload(state, {0: uniform_delta(state, 0.02)}, {0: 10}, round_t=1))
        with open(diag.global_csv, newline="") as handle:
            rows = list(csv.reader(handle))
        check("10a global header is complete", rows[0] == GLOBAL_COLUMNS)
        check("10b one row per round and group",
              len(rows) == 1 + 2 * 6, f"{len(rows)} lines for 6 groups x 2 rounds")
        with open(diag.client_csv, newline="") as handle:
            client_rows = list(csv.reader(handle))
        check("10c client header is complete", client_rows[0] == CLIENT_COLUMNS)
        with open(diag.summary_json) as handle:
            summary = json.load(handle)
        check("10d summary records both rounds", summary["diagnosed_rounds"] == [0, 1])
        check("10e summary keeps per-type aggregates",
              set(summary["by_type"]) == {"shared", "router", "expert"},
              str(sorted(summary["by_type"])))
        check("10f retention history per group",
              len(summary["by_group"]["Shared_Backbone"]["retention_by_round"]) == 2)
        check("10g expert correlation is reported",
              "corr_tokens_vs_update_norm" in summary["by_group"]["Expert_Block2_E0"])
    finally:
        shutil.rmtree(root)


def main():
    print("=" * 72)
    print("FedAvg diagnostics checks")
    print("=" * 72)
    test_param_groups()
    test_retention_aligned()
    test_cancellation()
    test_sample_weighting()
    test_pairwise_cosine()
    test_expert_activation_stats()
    test_zero_activation()
    test_aggregate_unchanged()
    test_disabled_is_free()
    test_headers_and_summary()
    print("-" * 72)
    print(f"PASS {PASS}  FAIL {FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
