"""Read-only update diagnostics for the FedAvg baseline (SwitchViT / MoE).

The module answers three questions about one FedAvg run without touching the
algorithm:

1. do clients push the same expert parameters in conflicting directions?
2. how much of the local update signal survives the sample-weighted average?
3. how much of the global update energy actually sits in the expert groups?

Everything is measured from the *real* uploads of the round
(``res_clients["models"]``) and the *real* FedAvg weights (``n_i / sum n_i``),
immediately before :meth:`fed.server.Server._aggregate_fedavg` mutates the
global state.  Nothing is retrained, no forward/backward pass is added, and no
tensor is written to.

Design notes
------------
* ``state_dict`` is split into 16 disjoint groups: 1 shared backbone, 3 router
  groups (blocks 2/4/6) and 12 expert groups (4 per MoE block).
* Per group and per client only one flat ``delta`` vector is materialised at a
  time; the ``100 x 9.5M`` client-update matrix is never built.
* Two streaming passes per group: the first accumulates the weighted aggregate
  and the local norms, the second the cosine with the aggregate direction and
  the normalised unit-vector sum used for the pairwise cosine mean.
* All statistics stay on the device of the uploads (only scalars leave the
  GPU), so the cost is a few vector reductions per client.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

GROUP_SHARED = "shared"
GROUP_ROUTER = "router"
GROUP_EXPERT = "expert"

# state-dict block indices are 0-based (moe_layers = [1, 3, 5]); the model is
# described with 1-based block numbers (blocks 2/4/6).
_ROUTER_RE = re.compile(r"^blocks\.(\d+)\.ffn\.router\.")
_EXPERT_RE = re.compile(r"^blocks\.(\d+)\.ffn\.experts\.(\d+)\.")

GLOBAL_COLUMNS = [
    "round",
    "group_type",
    "group_name",
    "num_tensors",
    "num_parameters",
    "selected_clients",
    "nonzero_update_clients",
    "mean_local_update_norm",
    "aggregated_update_norm",
    "retention_ratio",
    "pairwise_cosine_mean",
    "opposition_rate",
    "update_energy_share",
    "total_tokens",
    "clients_using",
    "active_sample_weight",
    "activation_tv_distance",
    "effective_active_clients",
    "inactive_clients_with_nonzero_update",
]

CLIENT_COLUMNS = [
    "round",
    "client_id",
    "group_name",
    "sample_count",
    "sample_weight",
    "local_update_norm",
    "cosine_to_aggregate",
    "token_count",
    "client_activation_frequency",
]


class ParamGroup:
    """One disjoint parameter group of the model."""

    __slots__ = ("name", "kind", "block", "expert", "tensors", "num_parameters")

    def __init__(self, name, kind, block, expert, tensors):
        self.name = name
        self.kind = kind
        self.block = block  # 1-based transformer block number, None for shared
        self.expert = expert  # expert index inside the block, None otherwise
        self.tensors = tensors
        self.num_parameters = None

    def __repr__(self):  # pragma: no cover - debugging aid
        return f"ParamGroup({self.name}, {len(self.tensors)} tensors)"


def parse_diag_rounds(raw) -> set:
    """Parse ``"0,1,25,50"`` (or a list) into a set of round indices."""
    if raw is None:
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {int(v) for v in raw}
    text = str(raw).strip()
    if not text:
        return set()
    rounds = set()
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        rounds.add(int(float(chunk)))
    return rounds


def build_param_groups(state_dict: Dict[str, torch.Tensor]) -> List[ParamGroup]:
    """Split a state dict into 1 shared + 3 router + 12 expert groups.

    Only floating-point tensors are grouped; integer buffers (if any) are skipped
    because they carry no update signal.  Every floating tensor lands in exactly
    one group, which is asserted here and re-checked by the unit tests.
    """
    shared: List[str] = []
    routers: Dict[int, List[str]] = {}
    experts: Dict[Tuple[int, int], List[str]] = {}

    for name, tensor in state_dict.items():
        if not torch.is_tensor(tensor) or not tensor.is_floating_point():
            continue
        match_expert = _EXPERT_RE.match(name)
        if match_expert:
            block = int(match_expert.group(1)) + 1
            expert = int(match_expert.group(2))
            experts.setdefault((block, expert), []).append(name)
            continue
        match_router = _ROUTER_RE.match(name)
        if match_router:
            block = int(match_router.group(1)) + 1
            routers.setdefault(block, []).append(name)
            continue
        shared.append(name)

    groups: List[ParamGroup] = []
    if shared:
        groups.append(ParamGroup("Shared_Backbone", GROUP_SHARED, None, None, sorted(shared)))
    for block in sorted(routers):
        groups.append(
            ParamGroup(f"Router_Block{block}", GROUP_ROUTER, block, None, sorted(routers[block]))
        )
    for block, expert in sorted(experts):
        groups.append(
            ParamGroup(
                f"Expert_Block{block}_E{expert}",
                GROUP_EXPERT,
                block,
                expert,
                sorted(experts[(block, expert)]),
            )
        )

    # Completeness / disjointness check (cheap, runs once per run).
    seen = [name for group in groups for name in group.tensors]
    floating = [n for n, t in state_dict.items() if torch.is_tensor(t) and t.is_floating_point()]
    if len(seen) != len(set(seen)):
        raise ValueError("A parameter was assigned to more than one diagnostic group.")
    if set(seen) != set(floating):
        missing = sorted(set(floating) - set(seen))
        raise ValueError(f"Parameters missing from the diagnostic groups: {missing[:5]}")
    return groups


def group_parameters(group: ParamGroup, state_dict: Dict[str, torch.Tensor]) -> int:
    """Number of scalar parameters in ``group``."""
    if group.num_parameters is None:
        group.num_parameters = int(sum(state_dict[n].numel() for n in group.tensors))
    return group.num_parameters


def _flat_delta(models, state_dict, names, client_id) -> torch.Tensor:
    """Return ``theta_i - theta_t`` of one group as a flat float32 vector.

    Only one client's group vector exists at a time; the full
    ``num_clients x num_parameters`` matrix is never formed.
    """
    chunks = []
    for name in names:
        chunks.append((models[client_id][name] - state_dict[name]).reshape(-1))
    if len(chunks) == 1:
        return chunks[0].float()
    return torch.cat(chunks).float()


def _fmt(value, ndigits: int = 6) -> str:
    """Format a float for CSV, mapping None/NaN/Inf to an empty field."""
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.{ndigits}f}"


def _corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Pearson correlation of two equal-length lists, None when undefined."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    n = float(len(xs))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    var_x = sum(v * v for v in dx)
    var_y = sum(v * v for v in dy)
    if var_x <= 0 or var_y <= 0:
        return None
    return float(sum(a * b for a, b in zip(dx, dy)) / math.sqrt(var_x * var_y))


class FedAvgDiagnostics:
    """Accumulate per-round FedAvg update diagnostics into CSV/JSON artefacts."""

    def __init__(self, cfg, state: Optional[Dict[str, torch.Tensor]] = None, log=None):
        self.cfg = cfg
        self.log = log
        self.enabled = bool(getattr(cfg, "fedavg_diagnostics", False))
        self.rounds = parse_diag_rounds(getattr(cfg, "fedavg_diag_rounds", None))
        dir_res = str(getattr(cfg, "dir_res", ".") or ".")
        self.dir = os.path.join(dir_res, "diagnostics")
        self.global_csv = os.path.join(self.dir, "fedavg_update_diagnostics.csv")
        self.client_csv = os.path.join(self.dir, "fedavg_client_update_diagnostics.csv")
        self.summary_json = os.path.join(self.dir, "fedavg_diagnostic_summary.json")

        self.groups: List[ParamGroup] = []
        self._state_ref = state
        self.rounds_done: List[int] = []
        self.group_history: Dict[str, List[Dict]] = {}
        self.activation_history: Dict[str, List[Tuple[float, float]]] = {}
        self.records: List[Dict] = []
        self._headers: set = set()
        self.total_seconds = 0.0

        if not self.enabled:
            return
        if state is not None:
            self.groups = build_param_groups(state)
        os.makedirs(self.dir, exist_ok=True)
        # Truncate so a rerun never mixes rows from a previous attempt.
        for path in (self.global_csv, self.client_csv):
            with open(path, "w", newline=""):
                pass
        if not self.rounds and self.log is not None:
            self.log.info(
                "[diag] fedavg_diagnostics is on but fedavg_diag_rounds is empty; "
                "no round will be instrumented."
            )

    # ------------------------------------------------------------------ helpers
    def should_run(self, round_t) -> bool:
        """True when this round is in the configured diagnostic round list."""
        if not self.enabled:
            return False
        return int(round_t) in self.rounds

    def describe_groups(self) -> List[str]:
        """One line per group, used for the startup log."""
        lines = []
        total = 0
        for group in self.groups:
            count = group_parameters(group, self._state_ref) if self._state_ref else None
            total += count or 0
            suffix = f" params={count:,}" if count is not None else ""
            lines.append(f"  {group.kind:<6s} {group.name:<20s} tensors={len(group.tensors)}{suffix}")
        if self._state_ref is not None:
            lines.append(f"  total grouped parameters={total:,} in {len(self.groups)} groups")
        return lines

    def _sample_weights(self, selected: Sequence[int], res_clients) -> Tuple[List[float], List]:
        """Return the FedAvg weights ``n_i / sum_j n_j`` over the selected clients.

        ``res_clients["sample_counts"]`` is the authoritative source (filled by
        the client when diagnostics are on).  ``cfg.rho`` is the same quantity
        normalised over all clients, so it is a safe fallback for offline use.
        """
        counts = res_clients.get("sample_counts") or {}
        if selected and all(int(c) in counts for c in selected):
            raw = [float(counts[int(c)]) for c in selected]
            display = [int(counts[int(c)]) for c in selected]
        else:
            rho = getattr(self.cfg, "rho", None)
            if rho is None:
                raise ValueError(
                    "FedAvg diagnostics need per-client sample counts; "
                    "neither res_clients['sample_counts'] nor cfg.rho is available."
                )
            raw = [float(rho[int(c)]) for c in selected]
            display = raw
        total = sum(raw)
        if total <= 0:
            raise ValueError("FedAvg diagnostics received zero total sample weight.")
        return [v / total for v in raw], display

    # ------------------------------------------------------------------ measure
    def _measure_group(
        self,
        group: ParamGroup,
        global_state,
        models,
        selected: Sequence[int],
        weights: Sequence[float],
        token_counts: Optional[Dict[int, Dict[int, List[int]]]],
    ) -> Dict:
        """Compute every per-group and per-client metric for one round."""
        names = group.tensors
        n_clients = len(selected)
        device = global_state[names[0]].device

        # ---- pass 1: weighted aggregate + local norms (streaming, one client)
        agg = None
        norms = torch.zeros(n_clients, dtype=torch.float32, device=device)
        for idx, client_id in enumerate(selected):
            delta = _flat_delta(models, global_state, names, client_id)
            if agg is None:
                agg = torch.zeros_like(delta)
            agg.add_(delta, alpha=float(weights[idx]))
            norms[idx] = torch.linalg.vector_norm(delta)
            del delta
        if agg is None:
            return {}

        norm_list = norms.tolist()
        agg_norm = float(torch.linalg.vector_norm(agg))
        weighted_mean_norm = float(sum(w * v for w, v in zip(weights, norm_list)))
        nonzero_mask = [v > 0.0 for v in norm_list]
        nonzero_count = int(sum(nonzero_mask))

        # ---- pass 2: cosine to the aggregate + normalised unit-vector sum
        dots = torch.zeros(n_clients, dtype=torch.float32, device=device)
        unit_sum = None
        valid_idx = [i for i in range(n_clients) if nonzero_mask[i]]
        unit_weights = [0.0] * n_clients
        if len(valid_idx) >= 2 and agg_norm > 0.0:
            total_valid_w = sum(weights[i] for i in valid_idx)
            if total_valid_w > 0:
                for i in valid_idx:
                    unit_weights[i] = weights[i] / total_valid_w

        need_dots = agg_norm > 0.0
        need_units = len(valid_idx) >= 2
        if need_dots or need_units:
            for idx, client_id in enumerate(selected):
                delta = _flat_delta(models, global_state, names, client_id)
                if need_dots:
                    dots[idx] = torch.dot(delta, agg)
                if need_units and unit_weights[idx] > 0.0:
                    if unit_sum is None:
                        unit_sum = torch.zeros_like(delta)
                    unit_sum.add_(delta, alpha=unit_weights[idx] / norm_list[idx])
                del delta

        dot_list = dots.tolist()
        cos_list = [
            (dot_list[i] / (norm_list[i] * agg_norm)) if (nonzero_mask[i] and agg_norm > 0) else float("nan")
            for i in range(n_clients)
        ]

        # ---- pairwise cosine mean (equivalent closed form, no N x N matrix)
        pairwise_cos = float("nan")
        if unit_sum is not None and len(valid_idx) >= 2:
            sum_w = sum(unit_weights)
            sum_w2 = sum(w * w for w in unit_weights if w > 0)
            denom = 1.0 - sum_w2
            if denom > 1e-12 and sum_w > 0:
                numerator = float(torch.linalg.vector_norm(unit_sum)) ** 2 - sum_w2
                pairwise_cos = numerator / denom
                pairwise_cos = max(-1.0, min(1.0, pairwise_cos))

        # ---- opposition rate: valid sample weight whose update fights the mean
        opposition = float("nan")
        if agg_norm > 0.0:
            valid_w_sum = sum(unit_weights[i] for i in valid_idx)
            if valid_w_sum > 0:
                opposition = float(
                    sum(unit_weights[i] for i in valid_idx if cos_list[i] < 0.0) / valid_w_sum
                )

        retention = agg_norm / (weighted_mean_norm + 1e-12)

        # ---- expert activation bookkeeping
        tokens_total = None
        clients_using = None
        active_sample_weight = None
        activation_tv = None
        effective_clients = None
        inactive_nonzero = None
        per_client_tokens = [None] * n_clients
        per_client_freq = [None] * n_clients

        if group.kind == GROUP_EXPERT and token_counts:
            block_counts = []
            for client_id in selected:
                layer = token_counts.get(int(client_id)) or {}
                vector = layer.get(int(group.block) - 1)  # state dict index = block - 1
                if vector is None:
                    block_counts.append(0)
                else:
                    block_counts.append(int(vector[group.expert]))
            per_client_tokens = block_counts
            tokens_total = int(sum(block_counts))
            clients_using = int(sum(1 for v in block_counts if v > 0))
            active_sample_weight = float(
                sum(w for w, v in zip(weights, block_counts) if v > 0)
            )
            if tokens_total > 0:
                q = [v / tokens_total for v in block_counts]
                activation_tv = 0.5 * float(sum(abs(p - qi) for p, qi in zip(weights, q)))
                sum_q2 = sum(v * v for v in q)
                effective_clients = 1.0 / sum_q2 if sum_q2 > 0 else float("nan")
                per_client_freq = q
            inactive_nonzero = int(
                sum(1 for v, m in zip(block_counts, nonzero_mask) if v == 0 and m)
            )

        return {
            "group": group,
            "selected": list(selected),
            "num_clients": n_clients,
            "nonzero_update_clients": nonzero_count,
            "mean_local_update_norm": weighted_mean_norm,
            "aggregated_update_norm": agg_norm,
            "retention_ratio": retention,
            "pairwise_cosine_mean": pairwise_cos,
            "opposition_rate": opposition,
            "energy_squared": agg_norm * agg_norm,
            "local_norms": norm_list,
            "cosines": cos_list,
            "tokens": per_client_tokens,
            "freqs": per_client_freq,
            "total_tokens": tokens_total,
            "clients_using": clients_using,
            "active_sample_weight": active_sample_weight,
            "activation_tv_distance": activation_tv,
            "effective_active_clients": effective_clients,
            "inactive_clients_with_nonzero_update": inactive_nonzero,
            "num_parameters": group_parameters(group, global_state),
        }

    # -------------------------------------------------------------------- record
    def record(self, round_t, global_state, res_clients) -> bool:
        """Measure one round; must be called *before* the FedAvg aggregation."""
        if not self.should_run(round_t):
            return False
        round_t = int(round_t)
        if round_t in self.rounds_done:
            return False
        selected = [int(c) for c in res_clients.get("selected_clients", [])]
        models = res_clients.get("models") or {}
        if not selected or not models:
            return False
        if not self.groups:
            self.groups = build_param_groups(global_state)

        started = time.perf_counter()
        weights, sample_counts = self._sample_weights(selected, res_clients)
        token_counts = res_clients.get("expert_token_counts") or {}

        with torch.no_grad():
            measured = []
            energy_total = 0.0
            for group in self.groups:
                stats = self._measure_group(
                    group, global_state, models, selected, weights, token_counts
                )
                if not stats:
                    continue
                energy_total += stats["energy_squared"]
                measured.append(stats)

        round_records = []
        global_rows = []
        client_rows = []
        for stats in measured:
            group: ParamGroup = stats["group"]
            share = stats["energy_squared"] / energy_total if energy_total > 0 else float("nan")
            row = {
                "round": round_t,
                "group_type": group.kind,
                "group_name": group.name,
                "num_tensors": len(group.tensors),
                "num_parameters": stats["num_parameters"],
                "selected_clients": stats["num_clients"],
                "nonzero_update_clients": stats["nonzero_update_clients"],
                "mean_local_update_norm": stats["mean_local_update_norm"],
                "aggregated_update_norm": stats["aggregated_update_norm"],
                "retention_ratio": stats["retention_ratio"],
                "pairwise_cosine_mean": stats["pairwise_cosine_mean"],
                "opposition_rate": stats["opposition_rate"],
                "update_energy_share": share,
                "total_tokens": stats["total_tokens"],
                "clients_using": stats["clients_using"],
                "active_sample_weight": stats["active_sample_weight"],
                "activation_tv_distance": stats["activation_tv_distance"],
                "effective_active_clients": stats["effective_active_clients"],
                "inactive_clients_with_nonzero_update": stats[
                    "inactive_clients_with_nonzero_update"
                ],
            }
            round_records.append(row)
            global_rows.append(
                [
                    row["round"],
                    row["group_type"],
                    row["group_name"],
                    row["num_tensors"],
                    row["num_parameters"],
                    row["selected_clients"],
                    row["nonzero_update_clients"],
                    _fmt(row["mean_local_update_norm"]),
                    _fmt(row["aggregated_update_norm"]),
                    _fmt(row["retention_ratio"]),
                    _fmt(row["pairwise_cosine_mean"]),
                    _fmt(row["opposition_rate"]),
                    _fmt(row["update_energy_share"]),
                    "" if row["total_tokens"] is None else row["total_tokens"],
                    "" if row["clients_using"] is None else row["clients_using"],
                    _fmt(row["active_sample_weight"]),
                    _fmt(row["activation_tv_distance"]),
                    _fmt(row["effective_active_clients"]),
                    (
                        ""
                        if row["inactive_clients_with_nonzero_update"] is None
                        else row["inactive_clients_with_nonzero_update"]
                    ),
                ]
            )

            for idx, client_id in enumerate(selected):
                for stats in measured:
                    group = stats["group"]
                    client_rows.append(
                        [
                            round_t,
                            int(client_id),
                            group.name,
                            _fmt(sample_counts[idx], 0),
                            _fmt(weights[idx]),
                            _fmt(stats["local_norms"][idx]),
                            _fmt(stats["cosines"][idx]),
                            "" if stats["tokens"][idx] is None else stats["tokens"][idx],
                            _fmt(stats["freqs"][idx]),
                        ]
                    )
                    if group.kind == GROUP_EXPERT and stats["tokens"][idx] is not None:
                        self.activation_history.setdefault(group.name, []).append(
                            (float(stats["tokens"][idx]), float(stats["local_norms"][idx]))
                        )

        self._append(self.global_csv, GLOBAL_COLUMNS, global_rows)
        self._append(self.client_csv, CLIENT_COLUMNS, client_rows)
        self.rounds_done.append(round_t)
        self.records.extend(round_records)
        for row in round_records:
            self.group_history.setdefault(row["group_name"], []).append(row)
        elapsed = time.perf_counter() - started
        self.total_seconds += elapsed
        self._write_summary()

        if self.log is not None:
            by_type = {}
            for row in round_records:
                by_type.setdefault(row["group_type"], []).append(row)
            parts = []
            for kind in (GROUP_SHARED, GROUP_ROUTER, GROUP_EXPERT):
                rows = by_type.get(kind)
                if not rows:
                    continue
                parts.append(
                    f"{kind} R={sum(r['retention_ratio'] for r in rows) / len(rows):.3f} "
                    f"cos={sum(r['pairwise_cosine_mean'] for r in rows) / len(rows):.3f} "
                    f"E={sum(r['update_energy_share'] for r in rows) / len(rows):.3f}"
                )
            self.log.info(
                f"[diag] round {round_t:>4d} | " + " | ".join(parts) + f" | {elapsed:.1f}s"
            )
        return True

    # --------------------------------------------------------------------- I/O
    def _append(self, path, columns, rows) -> None:
        if not rows:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if path not in self._headers:
                writer.writerow(columns)
                self._headers.add(path)
            writer.writerows(rows)

    def _write_summary(self) -> None:
        """Rewrite the JSON summary from everything recorded so far."""
        by_group = {}
        for name, rows in self.group_history.items():
            by_group[name] = {
                "group_type": rows[0]["group_type"],
                "rounds": [r["round"] for r in rows],
                "mean_retention_ratio": _mean([r["retention_ratio"] for r in rows]),
                "mean_pairwise_cosine": _mean([r["pairwise_cosine_mean"] for r in rows]),
                "mean_opposition_rate": _mean([r["opposition_rate"] for r in rows]),
                "mean_energy_share": _mean([r["update_energy_share"] for r in rows]),
                "retention_by_round": {r["round"]: r["retention_ratio"] for r in rows},
                "aggregated_update_norm_by_round": {
                    r["round"]: r["aggregated_update_norm"] for r in rows
                },
            }
            if rows[0]["group_type"] == GROUP_EXPERT:
                by_group[name].update(
                    {
                        "mean_total_tokens": _mean([r["total_tokens"] for r in rows]),
                        "mean_clients_using": _mean([r["clients_using"] for r in rows]),
                        "mean_active_sample_weight": _mean(
                            [r["active_sample_weight"] for r in rows]
                        ),
                        "mean_activation_tv_distance": _mean(
                            [r["activation_tv_distance"] for r in rows]
                        ),
                        "mean_effective_active_clients": _mean(
                            [r["effective_active_clients"] for r in rows]
                        ),
                        "mean_inactive_clients_with_nonzero_update": _mean(
                            [r["inactive_clients_with_nonzero_update"] for r in rows]
                        ),
                    }
                )
                pairs = self.activation_history.get(name, [])
                by_group[name]["corr_tokens_vs_update_norm"] = _corr(
                    [p[0] for p in pairs], [p[1] for p in pairs]
                )

        by_type = {}
        for kind in (GROUP_SHARED, GROUP_ROUTER, GROUP_EXPERT):
            rows = [r for r in self.records if r["group_type"] == kind]
            if not rows:
                continue
            by_type[kind] = {
                "num_groups": len({r["group_name"] for r in rows}),
                "mean_retention_ratio": _mean([r["retention_ratio"] for r in rows]),
                "mean_pairwise_cosine": _mean([r["pairwise_cosine_mean"] for r in rows]),
                "mean_opposition_rate": _mean([r["opposition_rate"] for r in rows]),
                "mean_energy_share": _mean([r["update_energy_share"] for r in rows]),
            }

        summary = {
            "config": {
                "alg": str(getattr(self.cfg, "alg", "")),
                "clients": int(getattr(self.cfg, "m", 0) or 0),
                "rounds": int(getattr(self.cfg, "T", 0) or 0),
                "frac": getattr(self.cfg, "frac", None),
                "server_lr": getattr(self.cfg, "server_lr", None),
                "seed": getattr(self.cfg, "seed", None),
                "fedavg_diag_rounds": sorted(self.rounds),
                "dir_alpha": getattr(self.cfg, "dir_alpha", None),
                "data_protocol": getattr(self.cfg, "data_protocol", None),
            },
            "diagnosed_rounds": sorted(self.rounds_done),
            "num_param_groups": len(self.groups),
            "param_groups": {
                "shared": [g.name for g in self.groups if g.kind == GROUP_SHARED],
                "router": [g.name for g in self.groups if g.kind == GROUP_ROUTER],
                "expert": [g.name for g in self.groups if g.kind == GROUP_EXPERT],
            },
            "by_type": by_type,
            "by_group": by_group,
            "total_diagnostic_seconds": round(self.total_seconds, 3),
        }
        with open(self.summary_json, "w") as handle:
            json.dump(summary, handle, indent=2, sort_keys=False)
            handle.write("\n")


def _mean(values: Iterable) -> Optional[float]:
    """Mean of the finite values, None when nothing is finite."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    return float(sum(finite) / len(finite))
