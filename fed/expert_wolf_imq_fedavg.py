"""WoLF-IMQ gated expert weighting on top of sample-weighted FedAvg.

Shared tensors are aggregated exactly like the FedAvg baseline (sample-count
weights, ``server_lr`` step).  Expert fc1/fc2 tensors are aggregated by a plain
weighted average whose per-client weight is

    alpha[i, l, e] = normalize( sample_weight[i] * q[i, l, e] )

where ``q`` is an inverse-multi-quadratic reliability built from the drift
between a client's *current* routing profile and its own *historical* profile:

    f[i, l, e] = c[i, l, e] / sum_e c[i, l, e]      # routing frequency this round
    d[i, l, e] = | f[i, l, e] - ema_old[i, l, e] |  # residual vs. the past prediction
    W          = ( 1 + (d / c)^2 )^(-1/2)           # WoLF-style IMQ kernel
    q          = W^2 = 1 / ( 1 + (d / c)^2 )

No CRAFT solve, no projection, no weight matching and no residual
normalisation are involved: the expert half is a weighted mean, exactly like
``expert_act_fedavg``, and only the weight source differs.

Bookkeeping rules (see the experiment spec):

* the EMA used as the prediction is the one holding *before* this round, so a
  client that has never been selected has no prediction -> ``q = 1``;
* the EMA is updated only after the aggregation weights have been computed, and
  a first observation initialises it directly to ``f`` (no warm-up decay);
* clients that were not selected keep their history untouched;
* a client with no valid dispatch statistics for a block keeps ``q = 1`` on that
  block and that block's history is not written.

With ``server_lr = 1.0`` and no history (or ``q`` constant) this reduces to the
complete sample-weighted FedAvg, which is asserted by the acceptance tests.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from fed.expert_act_fedavg import EXPERT_PARAM_PATTERN, ExpertActFedAvg
from utils.utils import apply_model_state

STATS_FILENAME = "wolf_imq_stats.csv"

STATS_COLUMNS = [
    "round",
    "block",
    "expert",
    "mean_q",
    "std_q",
    "min_q",
    "max_q",
    "mean_residual",
    "tv",
    "valid_clients",
    "history_clients",
]


class ExpertWoLFIMQFedAvg(ExpertActFedAvg):
    """FedAvg for shared tensors, WoLF-IMQ reliability x sample weight for experts.

    The parameter split (expert slot discovery, ``sample_alphas``, per-expert
    dispatch lookup) is inherited from :class:`ExpertActFedAvg` so there is only
    one definition of which tensors are "expert" tensors.
    """

    def __init__(self, cfg, model: torch.nn.Module):
        # The parent emits an ``expert_act_fedavg`` banner while discovering the
        # parameter groups; suppress it and print our own banner afterwards.
        self._mute_emit = True
        super().__init__(cfg, model)
        self._mute_emit = False

        self.beta = float(getattr(cfg, "wolf_beta", 0.9))
        self.imq_c = float(getattr(cfg, "wolf_imq_c", 0.1))
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"wolf_beta must be in [0, 1], got {self.beta}.")
        if not self.imq_c > 0.0:
            raise ValueError(f"wolf_imq_c must be > 0, got {self.imq_c}.")

        self.layers: Tuple[int, ...] = tuple(sorted({slot[0] for slot in self.slots}))
        self.experts_per_layer: Dict[int, int] = {
            layer: sum(1 for slot in self.slots if slot[0] == layer) for layer in self.layers
        }

        # (client_id, block_index) -> four-expert EMA of the routing frequency.
        self.ema: Dict[Tuple[int, int], np.ndarray] = {}

        dir_res = getattr(cfg, "dir_res", None)
        self.stats_path: Optional[str] = os.path.join(dir_res, STATS_FILENAME) if dir_res else None
        self._stats_rows_written = 0
        self._stats_round = 0

        self._emit(
            [
                f"expert_wolf_imq_fedavg | expert slots {len(self.slots)} "
                f"({self.expert_numel:,} params) | shared params {self.shared_numel:,} "
                f"(sample weights) | server step {float(cfg.server_lr):g}",
                f"  WoLF-IMQ: q = 1 / (1 + (|f - ema| / c)^2) | c = {self.imq_c:g} | "
                f"ema beta = {self.beta:g} | expert weight = "
                f"normalize(sample_weight * q)",
            ]
        )

    # ------------------------------------------------------------------ helpers
    def _emit(self, lines: Sequence[str]) -> None:
        """Silence the parent banner while the parameter groups are discovered."""
        if getattr(self, "_mute_emit", False):
            return
        super()._emit(lines)

    def _layer_counts(
        self, counts: dict, client_id: int, layer: int, num_experts: int
    ) -> np.ndarray:
        """Return the per-expert dispatch counts of one client on one block."""
        per_layer = counts.get(client_id) or {}
        vector = per_layer.get(layer) or []
        out = np.zeros(num_experts, dtype=np.float64)
        for expert in range(num_experts):
            if expert < len(vector):
                out[expert] = float(vector[expert])
        return out

    def _imq_q(self, residuals: np.ndarray) -> np.ndarray:
        """WoLF-IMQ reliability ``q = 1 / (1 + (d/c)^2)``."""
        scaled = residuals / self.imq_c
        return 1.0 / (1.0 + scaled * scaled)

    # --------------------------------------------------------------- aggregate
    @torch.no_grad()
    def aggregate(self, server, res_clients: dict) -> None:
        selected = [int(cid) for cid in res_clients["selected_clients"]]
        models = res_clients["models"]
        counts = res_clients.get("expert_token_counts")
        if counts is None:
            raise KeyError(
                "expert_wolf_imq_fedavg requires res_clients['expert_token_counts']; "
                "client-side dispatch counting was not enabled for this round."
            )

        sample_alphas = self._sample_alphas(server, selected)

        # ---- 1. routing frequency, residual against the *old* EMA, reliability.
        freq: Dict[int, Dict[int, Optional[np.ndarray]]] = {layer: {} for layer in self.layers}
        qvec: Dict[int, Dict[int, np.ndarray]] = {layer: {} for layer in self.layers}
        resid: Dict[int, Dict[int, np.ndarray]] = {layer: {} for layer in self.layers}
        valid: Dict[int, List[int]] = {layer: [] for layer in self.layers}
        hist: Dict[int, List[int]] = {layer: [] for layer in self.layers}
        tv: Dict[int, Optional[float]] = {}
        mean_resid: Dict[int, Optional[float]] = {}

        for layer in self.layers:
            num_experts = self.experts_per_layer[layer]
            tv_terms: List[float] = []
            resid_terms: List[float] = []
            for cid in selected:
                raw = self._layer_counts(counts, cid, layer, num_experts)
                total = float(raw.sum())
                if total <= 0.0:
                    # No usable dispatch statistics: neutral reliability, no history write.
                    freq[layer][cid] = None
                    qvec[layer][cid] = np.ones(num_experts, dtype=np.float64)
                    resid[layer][cid] = np.zeros(num_experts, dtype=np.float64)
                    continue
                current = raw / total
                freq[layer][cid] = current
                valid[layer].append(cid)

                old = self.ema.get((cid, layer))
                if old is None:
                    qvec[layer][cid] = np.ones(num_experts, dtype=np.float64)
                    resid[layer][cid] = np.zeros(num_experts, dtype=np.float64)
                    continue

                delta = np.abs(current - old)
                resid[layer][cid] = delta
                qvec[layer][cid] = self._imq_q(delta)
                hist[layer].append(cid)
                tv_terms.append(0.5 * float(delta.sum()))
                resid_terms.append(float(delta.mean()))

            tv[layer] = float(np.mean(tv_terms)) if tv_terms else None
            mean_resid[layer] = float(np.mean(resid_terms)) if resid_terms else None

        # ---- 2. expert aggregation weights (normalised inside each group).
        alphas: Dict[Tuple[int, int], Dict[int, float]] = {}
        for slot in self.slots:
            layer, expert = slot
            raw = {
                cid: sample_alphas[cid] * float(qvec[layer][cid][expert]) for cid in selected
            }
            total = sum(raw.values())
            if total <= 0.0:
                alphas[slot] = dict(sample_alphas)
            else:
                alphas[slot] = {cid: value / total for cid, value in raw.items()}

        # ---- 3. apply: shared tensors always use the sample weights.
        server_lr = float(self.cfg.server_lr)
        current_state = server.state
        next_state = {}
        for name, cur in current_state.items():
            if not cur.is_floating_point():
                next_state[name] = cur
                continue
            match = EXPERT_PARAM_PATTERN.match(name)
            if match is None:
                weights = sample_alphas
            else:
                weights = alphas[(int(match.group("layer")), int(match.group("expert")))]
            update = torch.zeros_like(cur)
            for cid in selected:
                weight = weights[cid]
                if weight:
                    update.add_(models[cid][name] - cur, alpha=weight)
            next_state[name] = cur + server_lr * update

        apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()

        # ---- 4. diagnostics (still using the pre-update EMA), then the EMA update.
        self._write_stats(qvec, tv, mean_resid, valid, hist)
        self._update_ema(selected, freq)

    def _update_ema(self, selected: Sequence[int], freq: Dict[int, Dict[int, Optional[np.ndarray]]]) -> None:
        """Fold this round's routing profile into the per-client history."""
        for layer in self.layers:
            for cid in selected:
                current = freq[layer].get(cid)
                if current is None:
                    continue
                key = (cid, layer)
                old = self.ema.get(key)
                if old is None:
                    self.ema[key] = current.copy()
                else:
                    self.ema[key] = self.beta * old + (1.0 - self.beta) * current

    # ----------------------------------------------------------------- logging
    def _write_stats(
        self,
        qvec: Dict[int, Dict[int, np.ndarray]],
        tv: Dict[int, Optional[float]],
        mean_resid: Dict[int, Optional[float]],
        valid: Dict[int, List[int]],
        hist: Dict[int, List[int]],
    ) -> None:
        """Append one row per (round, block, expert) to ``wolf_imq_stats.csv``."""
        self._stats_round += 1
        first_round = self._stats_round == 1

        rows: List[List[object]] = []
        summary: List[str] = []
        for layer in self.layers:
            tv_value = tv[layer]
            resid_value = mean_resid[layer]
            for expert in range(self.experts_per_layer[layer]):
                values = np.array(
                    [float(qvec[layer][cid][expert]) for cid in qvec[layer]], dtype=np.float64
                )
                rows.append(
                    [
                        self._stats_round,
                        layer,
                        expert,
                        f"{values.mean():.6f}",
                        f"{values.std():.6f}",
                        f"{values.min():.6f}",
                        f"{values.max():.6f}",
                        "" if resid_value is None else f"{resid_value:.6f}",
                        "" if tv_value is None else f"{tv_value:.6f}",
                        len(valid[layer]),
                        len(hist[layer]),
                    ]
                )
            summary.append(
                f"  block {layer}: q mean {np.mean([float(qvec[layer][c].mean()) for c in qvec[layer]]):.4f} | "
                f"residual {'-' if resid_value is None else f'{resid_value:.4f}'} | "
                f"tv {'-' if tv_value is None else f'{tv_value:.4f}'} | "
                f"valid {len(valid[layer])}/{len(qvec[layer])} | history {len(hist[layer])}"
            )

        every = int(getattr(self.cfg, "save_freq", 25) or 25)
        if first_round or (every > 0 and self._stats_round % every == 0):
            self._emit([f"expert_wolf_imq_fedavg | round {self._stats_round}"] + summary)

        if not self.stats_path:
            return

        directory = os.path.dirname(self.stats_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.stats_path, "w" if first_round else "a", newline="") as handle:
            writer = csv.writer(handle)
            if first_round:
                writer.writerow(STATS_COLUMNS)
            writer.writerows(rows)
        self._stats_rows_written += len(rows)
