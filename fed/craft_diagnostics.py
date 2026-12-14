"""Read-only diagnostics for CRAFT on the MoE experts.

Six questions, all answered from tensors the solver already holds:

1. ``eta_e`` / ``gamma_e`` -- how much of the aggregate update comes from the
   historical reference direction, and how much of that direction survives the
   projection onto the complement of the client-update row space.
2. ``P(c|e)`` / ``P(e|c)`` -- class-conditional routing of every MoE layer and
   its stability across rounds (cosine and Jensen-Shannon).
3. ``s^a`` / ``s^b`` / ``s^c`` -- per-client direction stability against the
   client's own last participation, against the aggregate, and against the
   leave-one-out mean of the other clients.
4. the singular spectrum of the client-update matrix ``U``: ``sigma_min``,
   ``sigma_max``, condition number, numerical rank, the rank the Moore-Penrose
   inverse actually keeps, and the share it drops.
5. ``E_align`` and ``R_conflict`` -- whether the solved update still meets the
   alignment target and how many clients still oppose it.
6. ``A_e`` -- the realised projection amplification.

Nothing here writes to a model, a client upload or a weight: the module only
consumes tensors the aggregation step has already computed.
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import torch

GROUP_COLUMNS = [
    "round", "group_key", "block", "expert", "tensor", "numel",
    "selected_clients", "usable_clients",
    "history_norm", "update_norm", "weight_norm",
    "eta", "gamma",
    "sigma_max", "sigma_min", "sigma_ratio", "condition_number",
    "rank_1e6", "rank_pinv", "rank_drop_ratio",
    "alignment_error", "conflict_rate", "conflict_rate_tol",
    "amplification", "correction_norm_ratio",
]

EXPERT_COLUMNS = [
    "round", "block", "expert", "numel", "variant",
    "eta", "gamma", "history_norm", "update_norm",
    "sigma_max", "sigma_min", "sigma_ratio", "condition_number",
    "rank_1e6", "rank_pinv", "rank_drop_ratio",
    "alignment_error", "conflict_rate", "amplification",
]

CLIENT_COLUMNS = [
    "round", "client_id", "block", "expert", "group_key", "tensor",
    "activation_count", "activation_share", "weight",
    "update_norm", "cos_to_aggregate", "cos_to_own_previous",
    "rounds_since_last", "cos_to_leave_one_out",
]

ROUTE_COLUMNS = [
    "round", "layer", "expert", "class", "tokens",
    "p_class_given_expert", "p_expert_given_class",
]

_INT_COLUMNS = {
    "round", "block", "expert", "class", "numel", "selected_clients",
    "usable_clients", "rank_1e6", "rank_pinv", "tokens", "client_id",
    "layer", "activation_count", "rounds_since_last",
}

# Labels of the batch being forwarded; filled by the client when the
# diagnostics are on and read by ``MoEFFN`` to attribute dispatched tokens to
# their true class.  A plain lookup, never a buffer.
_CURRENT_LABELS: Optional[torch.Tensor] = None


def set_current_labels(labels) -> None:
    """Stash the labels of the batch that is about to be forwarded."""
    global _CURRENT_LABELS
    _CURRENT_LABELS = labels


def clear_current_labels() -> None:
    """Drop the stashed labels."""
    global _CURRENT_LABELS
    _CURRENT_LABELS = None


def get_current_labels():
    """Return the stashed labels, or None outside a diagnostic forward."""
    return _CURRENT_LABELS


# --------------------------------------------------------------- math helpers
def pinv_rtol(shape: Sequence[int], dtype: torch.dtype) -> float:
    """Reproduce the relative tolerance ``torch.linalg.pinv`` uses by default."""
    return float(max(int(shape[0]), int(shape[1])) * torch.finfo(dtype).eps)


def spectrum_stats(
    update_matrix: torch.Tensor,
    history: torch.Tensor,
    numeric_tolerance: float = 1e-6,
) -> Dict[str, float]:
    """Singular spectrum of ``U`` and the null-space energy of ``history``.

    ``U`` is ``rows x d`` (one row per usable client); ``history`` is the
    previous layer update (zero in round 0).  The projector is built from the
    right singular vectors of the rank that ``torch.linalg.pinv`` keeps, so the
    ``d x d`` matrix is never formed.
    """
    if update_matrix.ndim != 2:
        raise ValueError("update_matrix must be 2-dimensional")
    rows, width = update_matrix.shape
    result = {
        "sigma_max": 0.0,
        "sigma_min": 0.0,
        "sigma_ratio": float("nan"),
        "condition_number": float("nan"),
        "rank_1e6": 0,
        "rank_pinv": 0,
        "rank_drop_ratio": float("nan"),
        "history_perp_sq": float("nan"),
        "history_norm_sq": float(torch.dot(history, history)) if history.numel() else 0.0,
    }
    if rows == 0:
        result["history_perp_sq"] = 0.0 if result["history_norm_sq"] == 0 else float("nan")
        return result

    _, singular, vh = torch.linalg.svd(update_matrix, full_matrices=False)
    sigma_max = float(singular[0]) if singular.numel() else 0.0
    sigma_min = float(singular[-1]) if singular.numel() else 0.0
    result["sigma_max"] = sigma_max
    result["sigma_min"] = sigma_min
    if sigma_max > 0:
        result["sigma_ratio"] = sigma_min / sigma_max
        result["condition_number"] = sigma_max / sigma_min if sigma_min > 0 else float("inf")
        mask_pinv = singular > pinv_rtol((rows, width), update_matrix.dtype) * sigma_max
        mask_numeric = singular > numeric_tolerance * sigma_max
        result["rank_pinv"] = int(mask_pinv.sum())
        result["rank_1e6"] = int(mask_numeric.sum())
        if result["rank_1e6"]:
            result["rank_drop_ratio"] = (
                result["rank_1e6"] - result["rank_pinv"]
            ) / result["rank_1e6"]

    history_norm_sq = result["history_norm_sq"]
    if history_norm_sq == 0:
        result["history_perp_sq"] = 0.0
        return result
    if result["rank_pinv"] == 0:
        result["history_perp_sq"] = float("nan")
        return result
    basis = vh[singular > pinv_rtol((rows, width), update_matrix.dtype) * sigma_max]
    perpendicular = history - basis.transpose(0, 1) @ (basis @ history)
    result["history_perp_sq"] = float(torch.dot(perpendicular, perpendicular))
    return result


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity of two vectors, NaN when either is zero."""
    na = float(torch.linalg.vector_norm(a))
    nb = float(torch.linalg.vector_norm(b))
    if na <= 0 or nb <= 0:
        return float("nan")
    return float(torch.dot(a, b) / (na * nb))


def js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Jensen-Shannon divergence (base 2)."""
    eps = 1e-12
    mean = [(a + b) / 2.0 for a, b in zip(p, q)]
    return 0.5 * _kl(p, mean, eps) + 0.5 * _kl(q, mean, eps)


def _kl(p: Sequence[float], q: Sequence[float], eps: float) -> float:
    total = 0.0
    for a, b in zip(p, q):
        if a > 0:
            total += a * math.log2(a / max(b, eps))
    return total


def cosine_similarity_of_vectors(p: Sequence[float], q: Sequence[float]) -> float:
    """Cosine similarity of two lists (used for routing distributions)."""
    dot = sum(a * b for a, b in zip(p, q))
    na = math.sqrt(sum(a * a for a in p))
    nb = math.sqrt(sum(b * b for b in q))
    if na <= 0 or nb <= 0:
        return float("nan")
    return dot / (na * nb)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Spearman correlation, average ranks for ties."""
    pairs = [(x, y) for x, y in zip(xs, ys) if _finite(x) and _finite(y)]
    if len(pairs) < 3:
        return None
    rx = _average_ranks([p[0] for p in pairs])
    ry = _average_ranks([p[1] for p in pairs])
    return _pearson(rx, ry)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Pearson correlation, ignoring non-finite pairs."""
    pairs = [(x, y) for x, y in zip(xs, ys) if _finite(x) and _finite(y)]
    if len(pairs) < 3:
        return None
    return _pearson([p[0] for p in pairs], [p[1] for p in pairs])


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    var_x = sum(v * v for v in dx)
    var_y = sum(v * v for v in dy)
    if var_x <= 0 or var_y <= 0:
        return None
    return float(sum(a * b for a, b in zip(dx, dy)) / math.sqrt(var_x * var_y))


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _fmt(value) -> str:
    if value is None or not _finite(value):
        return ""
    return f"{float(value):.6f}"


# ---------------------------------------------------------------------- class
class CRAFTDiagnostics:
    """Collect one CRAFT run's per-round diagnostics into files."""

    def __init__(self, cfg, log=None):
        self.cfg = cfg
        self.log = log
        self.enabled = bool(getattr(cfg, "craft_diagnostics", False))
        self.dir = os.path.join(str(getattr(cfg, "dir_res", ".") or "."), "diagnostics")
        self.group_csv = os.path.join(self.dir, "craft_group_diagnostics.csv")
        self.expert_csv = os.path.join(self.dir, "craft_expert_diagnostics.csv")
        self.client_csv = os.path.join(self.dir, "craft_client_diagnostics.csv")
        self.route_csv = os.path.join(self.dir, "craft_route_class.csv")
        self.summary_json = os.path.join(self.dir, "craft_diag_summary.json")

        self._headers = set()
        self.rounds_done: List[int] = []
        self.group_rows: List[Dict] = []
        self.expert_rows: List[Dict] = []
        self.client_points: List[Tuple[int, float, float, float, float]] = []
        self.route_points: List[Dict] = []
        self.group_key_meta: Dict[str, Tuple[int, int, str]] = {}
        self._pending: Dict[str, Dict] = {}
        self._pending_client_rows: List[Dict] = []
        self._pending_concat: List[Dict] = []
        self._previous_directions: Dict[Tuple, torch.Tensor] = {}
        self._previous_round: Dict[Tuple, int] = {}
        self.total_seconds = 0.0
        if not self.enabled:
            return
        os.makedirs(self.dir, exist_ok=True)
        for path in (self.group_csv, self.expert_csv, self.client_csv, self.route_csv):
            with open(path, "w", newline=""):
                pass

    # -------------------------------------------------------------- per group
    def on_group_solved(
        self,
        round_t: int,
        group_key: str,
        block: int,
        expert: int,
        tensor_name: str,
        raw_updates: torch.Tensor,
        usable_mask: torch.Tensor,
        directions: torch.Tensor,
        weights: torch.Tensor,
        history: torch.Tensor,
        layer_update: torch.Tensor,
        residual: torch.Tensor,
        client_ids: Sequence[int],
        activation_counts: Optional[Sequence[int]] = None,
    ) -> None:
        """Record one solved CRAFT layer group (24 per round).

        Everything is derived from the tensors the solver just produced and is
        discarded immediately, except the scalars and the per-client cosines.
        """
        if not self.enabled:
            return
        client_ids = [int(c) for c in client_ids]
        stats = spectrum_stats(directions, history)
        update_norm = float(torch.linalg.vector_norm(layer_update))
        history_norm = float(torch.linalg.vector_norm(history))
        weight_norm = float(torch.linalg.vector_norm(weights)) if weights.numel() else 0.0

        eta = stats["history_perp_sq"] / (update_norm**2) if update_norm > 0 else float("nan")
        gamma = stats["history_perp_sq"] / (history_norm**2) if history_norm > 0 else float("nan")
        if history_norm <= 0:
            # No reference direction this round (round 0): both shares are
            # undefined rather than zero, per the agreed convention.
            eta = float("nan")
            gamma = float("nan")

        projected = directions @ layer_update
        alignment_error = (
            float(torch.linalg.vector_norm(projected - weights)) / weight_norm
            if weight_norm > 0 and projected.numel() == weights.numel()
            else float("nan")
        )

        if update_norm > 0 and directions.shape[0] > 0:
            dots = directions @ (layer_update / update_norm)
            conflict_rate = float((dots < 0).float().mean())
            conflict_rate_tol = float((dots < -1e-6).float().mean())
        else:
            conflict_rate = conflict_rate_tol = float("nan")

        correction = layer_update - history
        residual_norm = float(torch.linalg.vector_norm(residual))
        correction_norm = float(torch.linalg.vector_norm(correction))
        amplification = correction_norm / residual_norm if residual_norm > 0 else float("nan")
        correction_norm_ratio = correction_norm / update_norm if update_norm > 0 else float("nan")

        self._pending[group_key] = {
            "meta": (block, expert, tensor_name),
            "stats": stats,
            "eta": eta,
            "gamma": gamma,
            "update_norm": update_norm,
            "history_norm": history_norm,
            "weight_norm": weight_norm,
            "alignment_error": alignment_error,
            "conflict_rate": conflict_rate,
            "conflict_rate_tol": conflict_rate_tol,
            "amplification": amplification,
            "correction_norm_ratio": correction_norm_ratio,
            "numel": int(directions.shape[1]),
            "usable": int(usable_mask.sum().item()),
            "selected": len(client_ids),
        }

        self._record_clients(
            round_t=round_t,
            group_key=group_key,
            block=block,
            expert=expert,
            tensor_name=tensor_name,
            raw_updates=raw_updates,
            usable_mask=usable_mask,
            weights=weights,
            layer_update=layer_update,
            update_norm=update_norm,
            client_ids=client_ids,
            activation_counts=activation_counts,
        )

    def _record_clients(
        self,
        round_t,
        group_key,
        block,
        expert,
        tensor_name,
        raw_updates,
        usable_mask,
        weights,
        layer_update,
        update_norm,
        client_ids,
        activation_counts,
    ) -> None:
        count = len(client_ids)
        if count == 0:
            return
        normals = torch.linalg.vector_norm(raw_updates, dim=1)
        keep_flags = usable_mask.tolist()
        usable_idx = [i for i, keep in enumerate(keep_flags) if keep]
        column_sum = raw_updates[usable_mask].sum(dim=0) if usable_idx else None
        unit_update = layer_update / update_norm if update_norm > 0 else None
        counts = list(activation_counts) if activation_counts is not None else [None] * count
        total_tokens = sum(c for c in counts if c is not None) if counts else 0

        for idx, client_id in enumerate(client_ids):
            keep = keep_flags[idx] if idx < len(keep_flags) else False
            norm_i = float(normals[idx])
            cos_b = cosine(raw_updates[idx], layer_update) if (keep and unit_update is not None) else float("nan")
            cos_c = float("nan")
            if keep and column_sum is not None and len(usable_idx) > 1:
                others = (column_sum - raw_updates[idx]) / (len(usable_idx) - 1)
                cos_c = cosine(raw_updates[idx], others)

            cos_a = float("nan")
            gap = None
            key = (group_key, int(client_id))
            if keep and norm_i > 0:
                direction = (raw_updates[idx] / norm_i).detach()
                previous = self._previous_directions.get(key)
                if previous is not None and int(previous.numel()) == int(direction.numel()):
                    cos_a = cosine(direction, previous.to(device=direction.device, dtype=direction.dtype))
                    gap = int(round_t) - int(self._previous_round.get(key, round_t))
                self._previous_directions[key] = direction.to("cpu", dtype=torch.float16)
                self._previous_round[key] = int(round_t)

            tokens_i = counts[idx] if idx < len(counts) else None
            self._pending_client_rows.append(
                {
                    "round": int(round_t),
                    "client_id": int(client_id),
                    "block": int(block),
                    "expert": int(expert),
                    "group_key": group_key,
                    "tensor": tensor_name,
                    "activation_count": tokens_i,
                    "activation_share": (tokens_i / total_tokens) if (tokens_i is not None and total_tokens) else None,
                    "weight": float(weights[idx]) if idx < weights.numel() else None,
                    "update_norm": norm_i,
                    "cos_to_aggregate": cos_b,
                    "cos_to_own_previous": cos_a,
                    "rounds_since_last": gap,
                    "cos_to_leave_one_out": cos_c,
                }
            )

    # ------------------------------------------------- per-expert (concatenated)
    def record_expert_concat(
        self,
        round_t: int,
        block: int,
        expert: int,
        raw_updates: torch.Tensor,
        history: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """Counterfactual: the expert's ``fc1``+``fc2`` as one 10 x 525568 matrix.

        The rows are re-normalised over the concatenated vector, so this is NOT
        what CRAFT actually solved; it is reported as a separate variant.
        """
        if not self.enabled or raw_updates.shape[0] == 0:
            return
        norms = torch.linalg.vector_norm(raw_updates, dim=1)
        keep = norms > 0
        if not bool(keep.any()):
            return
        directions = raw_updates[keep] / norms[keep].unsqueeze(1)
        usable_weights = weights[keep]
        usable_weights = usable_weights / usable_weights.sum() if usable_weights.sum() > 0 else usable_weights
        stats = spectrum_stats(directions, history)
        update = usable_weights @ directions  # weighted mean over concatenated rows
        update_norm = float(torch.linalg.vector_norm(update))
        history_norm = float(torch.linalg.vector_norm(history))
        weight_norm = float(torch.linalg.vector_norm(usable_weights))
        projected = directions @ update
        self._pending_concat.append(
            {
                "round": int(round_t),
                "block": int(block),
                "expert": int(expert),
                "numel": int(raw_updates.shape[1]),
                "variant": "concat_recompute",
                "eta": (stats["history_perp_sq"] / update_norm**2) if update_norm > 0 else float("nan"),
                "gamma": (stats["history_perp_sq"] / history_norm**2) if history_norm > 0 else float("nan"),
                "history_norm": history_norm,
                "update_norm": update_norm,
                "sigma_max": stats["sigma_max"],
                "sigma_min": stats["sigma_min"],
                "sigma_ratio": stats["sigma_ratio"],
                "condition_number": stats["condition_number"],
                "rank_1e6": stats["rank_1e6"],
                "rank_pinv": stats["rank_pinv"],
                "rank_drop_ratio": stats["rank_drop_ratio"],
                "alignment_error": (
                    float(torch.linalg.vector_norm(projected - usable_weights)) / weight_norm
                    if weight_norm > 0
                    else float("nan")
                ),
                "conflict_rate": (
                    float(((directions @ (update / update_norm)) < 0).float().mean())
                    if update_norm > 0
                    else float("nan")
                ),
                "amplification": float("nan"),
            }
        )

    # ------------------------------------------------------------- end of round
    def end_round(self, round_t: int, route_counts=None) -> None:
        """Write every CSV row of this round and refresh the summary."""
        if not self.enabled:
            return
        started = time.perf_counter()
        group_rows = []
        rollup: Dict[Tuple[int, int], Dict[str, object]] = defaultdict(
            lambda: {"perp": 0.0, "update_sq": 0.0, "history_sq": 0.0, "numel": 0,
                     "align": [], "conflict": [], "usable": 0}
        )
        for group_key, payload in self._pending.items():
            block, expert, tensor_name = payload["meta"]
            stats = payload["stats"]
            group_rows.append(
                {
                    "round": int(round_t),
                    "group_key": group_key,
                    "block": block,
                    "expert": expert,
                    "tensor": tensor_name,
                    "numel": payload["numel"],
                    "selected_clients": payload["selected"],
                    "usable_clients": payload["usable"],
                    "history_norm": payload["history_norm"],
                    "update_norm": payload["update_norm"],
                    "weight_norm": payload["weight_norm"],
                    "eta": payload["eta"],
                    "gamma": payload["gamma"],
                    "sigma_max": stats["sigma_max"],
                    "sigma_min": stats["sigma_min"],
                    "sigma_ratio": stats["sigma_ratio"],
                    "condition_number": stats["condition_number"],
                    "rank_1e6": stats["rank_1e6"],
                    "rank_pinv": stats["rank_pinv"],
                    "rank_drop_ratio": stats["rank_drop_ratio"],
                    "alignment_error": payload["alignment_error"],
                    "conflict_rate": payload["conflict_rate"],
                    "conflict_rate_tol": payload["conflict_rate_tol"],
                    "amplification": payload["amplification"],
                    "correction_norm_ratio": payload["correction_norm_ratio"],
                }
            )
            bucket = rollup[(block, expert)]
            if _finite(stats["history_perp_sq"]):
                bucket["perp"] = bucket["perp"] + stats["history_perp_sq"]
            bucket["update_sq"] = bucket["update_sq"] + payload["update_norm"] ** 2
            bucket["history_sq"] = bucket["history_sq"] + payload["history_norm"] ** 2
            bucket["numel"] = bucket["numel"] + payload["numel"]
            bucket["align"].append(payload["alignment_error"])
            bucket["conflict"].append(payload["conflict_rate"])
            bucket["usable"] = max(bucket["usable"], payload["usable"])

        expert_rows = []
        for (block, expert), bucket in sorted(rollup.items()):
            expert_rows.append(
                {
                    "round": int(round_t),
                    "block": block,
                    "expert": expert,
                    "numel": bucket["numel"],
                    "variant": "rollup_actual",
                    "eta": (bucket["perp"] / bucket["update_sq"]) if bucket["update_sq"] > 0 else float("nan"),
                    "gamma": (bucket["perp"] / bucket["history_sq"]) if bucket["history_sq"] > 0 else float("nan"),
                    "history_norm": math.sqrt(bucket["history_sq"]),
                    "update_norm": math.sqrt(bucket["update_sq"]),
                    "sigma_max": float("nan"),
                    "sigma_min": float("nan"),
                    "sigma_ratio": float("nan"),
                    "condition_number": float("nan"),
                    "rank_1e6": None,
                    "rank_pinv": None,
                    "rank_drop_ratio": float("nan"),
                    "alignment_error": sum(bucket["align"]) / len(bucket["align"]),
                    "conflict_rate": sum(bucket["conflict"]) / len(bucket["conflict"]),
                    "amplification": float("nan"),
                }
            )
        expert_rows.extend(self._pending_concat)

        self._append(self.group_csv, GROUP_COLUMNS, group_rows)
        self._append(self.expert_csv, EXPERT_COLUMNS, expert_rows)
        self._append(self.client_csv, CLIENT_COLUMNS, self._pending_client_rows)
        if route_counts:
            self._write_route_rows(round_t, route_counts)

        self.group_rows.extend(group_rows)
        self.expert_rows.extend(expert_rows)
        for row in self._pending_client_rows:
            self.client_points.append(
                (
                    int(round_t),
                    _to_float(row["activation_count"]),
                    _to_float(row["cos_to_own_previous"]),
                    _to_float(row["cos_to_aggregate"]),
                    _to_float(row["cos_to_leave_one_out"]),
                )
            )
        self.rounds_done.append(int(round_t))
        self._pending = {}
        self._pending_client_rows = []
        self._pending_concat = []
        elapsed = time.perf_counter() - started
        self.total_seconds += elapsed
        self._write_summary()
        if self.log is not None:
            etas = [r["eta"] for r in group_rows if _finite(r["eta"])]
            ranks = [r["rank_pinv"] for r in group_rows if r["rank_pinv"] is not None]
            self.log.info(
                f"[craft-diag] round {int(round_t):>4d} | eta "
                f"{sum(etas) / len(etas):.4f} | pinv rank "
                f"{sum(ranks) / len(ranks):.2f} | {elapsed:.2f}s"
                if etas and ranks
                else f"[craft-diag] round {int(round_t):>4d} | {elapsed:.2f}s"
            )

    # ------------------------------------------------------------- route stats
    def _write_route_rows(self, round_t: int, route_counts) -> None:
        """Turn per-client ``{layer: [E x C]}`` counters into routing tables."""
        pooled: Dict[int, torch.Tensor] = {}
        for counts in route_counts.values():
            for layer, matrix in counts.items():
                tensor = matrix if torch.is_tensor(matrix) else torch.as_tensor(matrix)
                tensor = tensor.float()
                pooled[layer] = tensor.clone() if layer not in pooled else pooled[layer] + tensor
        rows = []
        for layer, matrix in sorted(pooled.items()):
            num_experts, num_classes = matrix.shape
            per_expert = matrix.sum(dim=1)
            per_class = matrix.sum(dim=0)
            for expert in range(num_experts):
                for cls in range(num_classes):
                    tokens = float(matrix[expert, cls])
                    rows.append(
                        {
                            "round": int(round_t),
                            "layer": int(layer),
                            "expert": int(expert),
                            "class": int(cls),
                            "tokens": int(tokens),
                            "p_class_given_expert": (tokens / float(per_expert[expert])) if per_expert[expert] > 0 else None,
                            "p_expert_given_class": (tokens / float(per_class[cls])) if per_class[cls] > 0 else None,
                        }
                    )
        if not rows:
            return
        self._append(self.route_csv, ROUTE_COLUMNS, rows)
        # keep compact per-(layer, expert) class vectors for cross-round similarity
        for layer, matrix in sorted(pooled.items()):
            for expert in range(matrix.shape[0]):
                vector = matrix[expert]
                total = float(vector.sum())
                self.route_points.append(
                    {
                        "round": int(round_t),
                        "layer": int(layer),
                        "expert": int(expert),
                        "p_ce": [float(v) / total for v in vector] if total > 0 else None,
                    }
                )

    # -------------------------------------------------------------------- I/O
    def _append(self, path: str, columns: Sequence[str], rows: Sequence[Dict]) -> None:
        if not rows:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if path not in self._headers:
                writer.writerow(columns)
                self._headers.add(path)
            for row in rows:
                line = []
                for column in columns:
                    value = row.get(column)
                    if isinstance(value, str):
                        line.append(value)
                    elif column in _INT_COLUMNS:
                        line.append("" if value is None else int(value))
                    else:
                        line.append(_fmt(value))
                writer.writerow(line)

    def _write_summary(self) -> None:
        stages = {
            "early_1_100": (1, 100),
            "middle_101_300": (101, 300),
            "late_301_500": (301, 500),
            "all_1_500": (1, 10**9),
        }
        summary = {
            "config": {
                "alg": str(getattr(self.cfg, "alg", "")),
                "clients": int(getattr(self.cfg, "m", 0) or 0),
                "frac": getattr(self.cfg, "frac", None),
                "rounds": int(getattr(self.cfg, "T", 0) or 0),
                "lr": getattr(self.cfg, "lr", None),
                "server_lr": getattr(self.cfg, "server_lr", None),
                "seed": getattr(self.cfg, "seed", None),
            },
            "diagnosed_rounds": len(self.rounds_done),
            "total_diagnostic_seconds": round(self.total_seconds, 3),
            "stages": {name: self._stage_stats(lo, hi) for name, (lo, hi) in stages.items()},
            "routing_similarity": self._routing_similarity(),
        }
        with open(self.summary_json, "w") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")

    def _stage_stats(self, lo: int, hi: int) -> Dict:
        def values(rows, field):
            return [r[field] for r in rows if lo <= r["round"] <= hi and _finite(r.get(field))]

        def mean(items):
            return float(sum(items) / len(items)) if items else None

        groups = [r for r in self.group_rows if lo <= r["round"] <= hi]
        experts = [r for r in self.expert_rows if r["variant"] == "rollup_actual" and lo <= r["round"] <= hi]
        concat = [r for r in self.expert_rows if r["variant"] == "concat_recompute" and lo <= r["round"] <= hi]
        points = [p for p in self.client_points if lo <= p[0] <= hi]
        activations = [p[1] for p in points]
        cos_prev = [p[2] for p in points]
        cos_agg = [p[3] for p in points]
        cos_loo = [p[4] for p in points]
        return {
            "rounds": [lo, min(hi, max(self.rounds_done) if self.rounds_done else hi)],
            "group_eta": mean(values(groups, "eta")),
            "group_gamma": mean(values(groups, "gamma")),
            "group_sigma_ratio": mean(values(groups, "sigma_ratio")),
            "group_condition_number": mean(values(groups, "condition_number")),
            "group_rank_1e6": mean(values(groups, "rank_1e6")),
            "group_rank_pinv": mean(values(groups, "rank_pinv")),
            "group_rank_drop_ratio": mean(values(groups, "rank_drop_ratio")),
            "group_alignment_error": mean(values(groups, "alignment_error")),
            "group_conflict_rate": mean(values(groups, "conflict_rate")),
            "group_amplification": mean(values(groups, "amplification")),
            "expert_eta_actual": mean(values(experts, "eta")),
            "expert_gamma_actual": mean(values(experts, "gamma")),
            "expert_eta_concat": mean(values(concat, "eta")),
            "expert_sigma_ratio_concat": mean(values(concat, "sigma_ratio")),
            "client_cos_aggregate": mean([v for v in cos_agg if _finite(v)]),
            "client_cos_previous": mean([v for v in cos_prev if _finite(v)]),
            "client_cos_loo": mean([v for v in cos_loo if _finite(v)]),
            "spearman_activation_vs_cos_previous": spearman(activations, cos_prev),
            "spearman_activation_vs_cos_aggregate": spearman(activations, cos_agg),
            "spearman_activation_vs_cos_loo": spearman(activations, cos_loo),
            "pearson_activation_vs_cos_previous": pearson(activations, cos_prev),
            "pearson_activation_vs_cos_aggregate": pearson(activations, cos_agg),
            "pearson_activation_vs_cos_loo": pearson(activations, cos_loo),
        }

    def _routing_similarity(self) -> Dict:
        """Adjacent-round and first-vs-last similarity of both routing laws."""
        if not self.route_points:
            return {}
        by_key: Dict[Tuple[int, int], List[Dict]] = defaultdict(list)
        for point in self.route_points:
            by_key[(point["layer"], point["expert"])].append(point)

        out = {}
        for (layer, expert), points in sorted(by_key.items()):
            points = sorted(points, key=lambda p: p["round"])
            adjacent_cos, adjacent_js = [], []
            for previous, current in zip(points, points[1:]):
                if previous["p_ce"] is None or current["p_ce"] is None:
                    continue
                adjacent_cos.append(cosine_similarity_of_vectors(previous["p_ce"], current["p_ce"]))
                adjacent_js.append(js_divergence(previous["p_ce"], current["p_ce"]))
            first_last = {"cosine": None, "js": None}
            if len(points) >= 2 and points[0]["p_ce"] and points[-1]["p_ce"]:
                first_last["cosine"] = cosine_similarity_of_vectors(points[0]["p_ce"], points[-1]["p_ce"])
                first_last["js"] = js_divergence(points[0]["p_ce"], points[-1]["p_ce"])

            def mean(items):
                items = [v for v in items if _finite(v)]
                return float(sum(items) / len(items)) if items else None

            out[f"layer{layer}_expert{expert}"] = {
                "adjacent_cosine_mean": mean(adjacent_cos),
                "adjacent_js_mean": mean(adjacent_js),
                "first_last_cosine": first_last["cosine"],
                "first_last_js": first_last["js"],
                "rounds": len(points),
            }
        return out


def _to_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")
