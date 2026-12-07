"""Permutation matching for federated MoE aggregation.

The matching objective is ported from the **corrected** CIFAR-10 MoE weight
matching of the Figure-40 reproduction (``lmc-moe`` branch ``repro/figure40``,
``src/utils.py::compute_weights_cost_matrices`` and
``src/weight_matching.py::weight_matching``), which is a JAX port of Git Re-Basin
(Ainsworth et al., 2023).  Only the two pieces named in the task are reused:

1. **expert numbering** - a Gram-matrix cost that is invariant to the ordering of
   the hidden units inside an expert, solved as a small linear assignment;
2. **expert-internal hidden units** - the Git-Re-Basin MLP objective for a single
   hidden layer (one Hungarian solve; a single permutable group converges after
   one iteration, which is also what ``test_weight_matching()`` asserts in the
   reference code).

Everything else in the model (attention, LayerNorm, patch embedding, head) is
left untouched, so the alignment ``P`` is the identity on those tensors.

Parameter layout (PyTorch ``state_dict`` of :class:`fed.moe_nets.MoEBlock`)::

    {prefix}.gate.weight              (E, d_model)
    {prefix}.gate.bias                (E,)
    {prefix}.experts.{e}.0.weight     (h, d_model)
    {prefix}.experts.{e}.0.bias       (h,)
    {prefix}.experts.{e}.2.weight     (d_model, h)
    {prefix}.experts.{e}.2.bias       (d_model,)

Permutation convention everywhere in this file::

    perm[slot] = client_index

i.e. ``perm`` answers "which expert / hidden unit of the client has to be moved
into global slot ``j``".  For a tensor whose *permuted axis* is ``axis`` the
aligned tensor is ``tensor.index_select(axis, perm)``.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

__all__ = [
    "moe_prefixes",
    "expert_keys",
    "expert_cost_matrix",
    "match_experts",
    "hidden_cost_matrix",
    "match_hidden",
    "align_client_state",
]


# --------------------------------------------------------------------------- #
# naming helpers
# --------------------------------------------------------------------------- #
def moe_prefixes(state) -> list[str]:
    """Return the sorted ``...blocks.L.moe`` prefixes present in a state dict."""
    prefixes = set()
    token = ".moe.gate.weight"
    for key in state.keys():
        if token in key:
            # keep the ".moe" part: the prefix addresses the MoEBlock itself
            prefixes.add(key[: -len(".gate.weight")])
    return sorted(prefixes, key=lambda p: int(p.split(".")[1]) if "." in p else 0)


def expert_keys(prefix: str, e: int) -> tuple[str, str, str, str]:
    """Keys of the four tensors making up expert ``e`` (up-proj then down-proj)."""
    return (
        f"{prefix}.experts.{e}.0.weight",
        f"{prefix}.experts.{e}.0.bias",
        f"{prefix}.experts.{e}.2.weight",
        f"{prefix}.experts.{e}.2.bias",
    )


def num_experts(state, prefix: str) -> int:
    """Number of experts routed by the gate of ``prefix``."""
    return int(state[f"{prefix}.gate.weight"].shape[0])


# --------------------------------------------------------------------------- #
# 1. expert numbering: Gram cost, invariant to hidden-unit order
# --------------------------------------------------------------------------- #
def _expert_grams(state, prefix: str, e: int):
    """Return the two hidden-order-invariant Gram matrices of expert ``e``.

    Mirrors ``compute_weights_cost_matrices`` of the reference:

        W1_aug = [[W1], [b1]]        (d+1, h)      (bias as a constant input)
        G1     = W1_aug @ W1_aug.T   (d+1, d+1)    sum over hidden units
        W2_aug = [[W2], [b2]]        (h+1, d)
        G2     = W2_aug.T @ W2_aug   (d, d)        sum over hidden units

    ``G1`` and ``G2`` are unchanged when the ``h`` hidden units are renumbered,
    which is exactly what makes them usable for expert identification.
    """
    w1, b1, w2, b2 = (state[k] for k in expert_keys(prefix, e))
    # w1 (h, d) -> transposed to the reference (d, h) layout
    w1_aug = torch.cat([w1.t(), b1.unsqueeze(0)], dim=0)          # (d+1, h)
    g1 = w1_aug @ w1_aug.t()                                      # (d+1, d+1)
    # w2 (d, h) -> transposed to the reference (h, d) layout
    w2_aug = torch.cat([w2.t(), b2.unsqueeze(0)], dim=0)          # (h+1, d)
    g2 = w2_aug.t() @ w2_aug                                      # (d, d)
    return g1, g2


def expert_cost_matrix(state_ref, state_cli, prefix: str) -> np.ndarray:
    """``D[j, c]`` = Gram cost between global expert ``j`` and client expert ``c``.

    ``cost = sqrt(||dG1||_F^2 + ||dG2||_F^2)``, as in the reference.
    """
    n_experts = num_experts(state_ref, prefix)
    grams_ref = [_expert_grams(state_ref, prefix, e) for e in range(n_experts)]
    grams_cli = [_expert_grams(state_cli, prefix, e) for e in range(n_experts)]
    cost = np.zeros((n_experts, n_experts), dtype=np.float64)
    for j in range(n_experts):
        for c in range(n_experts):
            d1 = torch.linalg.matrix_norm(grams_ref[j][0] - grams_cli[c][0])
            d2 = torch.linalg.matrix_norm(grams_ref[j][1] - grams_cli[c][1])
            cost[j, c] = float(torch.sqrt(d1 * d1 + d2 * d2))
    return cost


def match_experts(state_ref, state_cli, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Solve the expert assignment.  Returns ``(perm, cost_matrix)``."""
    cost = expert_cost_matrix(state_ref, state_cli, prefix)
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(cost.shape[0], dtype=np.int64)
    perm[rows] = cols
    return perm, cost


# --------------------------------------------------------------------------- #
# 2. hidden units inside a matched expert: Git-Re-Basin MLP objective
# --------------------------------------------------------------------------- #
def hidden_cost_matrix(w1_ref, b1_ref, w2_ref, w1_cli, b1_cli, w2_cli) -> torch.Tensor:
    """``A[i, j]`` = alignment score between global hidden unit ``i`` and client ``j``.

    This is the single-group form of ``weight_matching``'s cost: every parameter
    that touches the permuted axis contributes a dot product, with that axis
    excluded (so the matrix does not depend on its own permutation)::

        A = W1_ref @ W1_cli.T                    up-projection   (h, h)
          + W2_ref.T @ W2_cli                    down-projection (h, h)
          + b1_ref[:, None] * b1_cli[None, :]    bias of the up-projection

    Both projections are contracted over ``d_model``, so ``A`` is ``(h, h)``.
    """
    return (
        w1_ref @ w1_cli.t()
        + w2_ref.t() @ w2_cli
        + b1_ref.unsqueeze(1) * b1_cli.unsqueeze(0)
    )


def _diagonal_is_optimal(score: torch.Tensor) -> bool:
    """True when the identity assignment already attains every row maximum.

    Identical to the identity permutation being a maximum-weight perfect
    matching, so it lets us skip the O(h^3) Hungarian solve without changing the
    result.  This matters a lot here: in FedAvg every client starts from the very
    same global weights, so the vast majority of solves would return the identity.
    """
    return bool((score.diagonal() >= score.max(dim=1).values).all())


def match_hidden(
    w1_ref, b1_ref, w2_ref, w1_cli, b1_cli, w2_cli
) -> tuple[np.ndarray, bool]:
    """Return ``(perm, solved)``; ``perm[i]`` is the client unit for global slot ``i``."""
    score = hidden_cost_matrix(w1_ref, b1_ref, w2_ref, w1_cli, b1_cli, w2_cli)
    if _diagonal_is_optimal(score):
        return np.arange(score.shape[0], dtype=np.int64), False
    score_np = score.detach().float().cpu().numpy()
    rows, cols = linear_sum_assignment(score_np, maximize=True)
    perm = np.empty(score_np.shape[0], dtype=np.int64)
    perm[rows] = cols
    return perm, True


# --------------------------------------------------------------------------- #
# 3. apply the alignment to a client state
# --------------------------------------------------------------------------- #
def _identity(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.int64)


def align_client_state(
    state_ref,
    state_cli,
    prefixes: list[str] | None = None,
    mode: str = "match",
    keep_perms: bool = False,
):
    """Align one client state to the reference (global) state.

    Args:
        state_ref: global parameters ``theta_t``.
        state_cli: client parameters ``theta_i,t``.
        prefixes: MoE block prefixes to align (default: all found in ``state_ref``).
        mode: ``"match"`` (real alignment) or ``"identity"`` (forced identity,
            used by the equivalence test).
        keep_perms: also return the permutations for auditing.

    Returns:
        ``(moe_tensors, stats)`` where ``moe_tensors`` maps *only the aligned MoE
        keys* to new tensors (all other keys keep the client value), and ``stats``
        counts how many permutations were non-identity.
    """
    if prefixes is None:
        prefixes = moe_prefixes(state_ref)
    device = state_ref[next(iter(state_ref))].device
    out: dict[str, torch.Tensor] = {}
    stats = {
        "expert_perm_total": 0,
        "expert_perm_nonidentity": 0,
        "hidden_unit_total": 0,
        "hidden_unit_moved": 0,
        "hidden_expert_total": 0,
        "hidden_expert_nonidentity": 0,
        "hungarian_solves": 0,
    }
    perms: dict[str, object] = {}

    for prefix in prefixes:
        n_experts = num_experts(state_ref, prefix)
        gate_w = state_cli[f"{prefix}.gate.weight"]
        gate_b = state_cli[f"{prefix}.gate.bias"]

        if mode == "match":
            expert_perm, _ = match_experts(state_ref, state_cli, prefix)
        else:
            expert_perm = _identity(n_experts)

        stats["expert_perm_total"] += 1
        if not np.array_equal(expert_perm, _identity(n_experts)):
            stats["expert_perm_nonidentity"] += 1

        # Router rows follow the experts: gate row j must describe expert perm[j].
        out[f"{prefix}.gate.weight"] = gate_w.index_select(0, torch.as_tensor(expert_perm).to(device))
        out[f"{prefix}.gate.bias"] = gate_b.index_select(0, torch.as_tensor(expert_perm).to(device))

        expert_perms = []
        for slot in range(n_experts):
            client_e = int(expert_perm[slot])
            ref_keys, cli_keys = expert_keys(prefix, slot), expert_keys(prefix, client_e)
            w1_ref, b1_ref, w2_ref = (state_ref[k] for k in ref_keys[:3])
            w1_cli, b1_cli, w2_cli = (state_cli[k] for k in cli_keys[:3])
            b2_cli = state_cli[cli_keys[3]]

            if mode == "match":
                hidden_perm, solved = match_hidden(w1_ref, b1_ref, w2_ref, w1_cli, b1_cli, w2_cli)
                stats["hungarian_solves"] += int(solved)
            else:
                hidden_perm = _identity(w1_cli.shape[0])

            idx = torch.as_tensor(hidden_perm).to(device)
            out[ref_keys[0]] = w1_cli.index_select(0, idx)       # up-proj rows
            out[ref_keys[1]] = b1_cli.index_select(0, idx)       # up-proj bias
            out[ref_keys[2]] = w2_cli.index_select(1, idx)       # down-proj columns
            out[ref_keys[3]] = b2_cli                            # down-proj bias kept

            moved = int((hidden_perm != _identity(hidden_perm.size)).sum())
            stats["hidden_unit_total"] += hidden_perm.size
            stats["hidden_unit_moved"] += moved
            stats["hidden_expert_total"] += 1
            if moved:
                stats["hidden_expert_nonidentity"] += 1
            expert_perms.append(hidden_perm)

        if keep_perms:
            perms[prefix] = {"experts": expert_perm, "hidden": expert_perms}

    if keep_perms:
        stats["perms"] = perms
    return out, stats
