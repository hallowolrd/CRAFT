"""FedAvg aggregation preceded by a per-client weight-matching alignment.

The aggregation rule is exactly the one of the FedAvg baseline
(:meth:`fed.server.Server._aggregate_fedavg`); the only difference is that each
client's upload is first mapped onto the current global slot by
:func:`fed.wm.align_client_state`:

    theta_{t+1} = theta_t + server_lr * sum_i p_i * (P_i(theta_i) - theta_t)
                = sum_i p_i P_i(theta_i)                       (server_lr = 1)

with ``p_i = n_i / sum_j n_j`` taken from the same ``cfg.rho`` the baseline uses.
Because the baseline aggregates **deltas**, the alignment is applied to the full
client parameters first and the delta is rebuilt against the untouched global
state, as required by the task specification.

``P_i`` is the identity on every non-MoE tensor (attention, LayerNorm, patch
embedding, head), so those deltas are bit-identical to the FedAvg baseline.
"""

from __future__ import annotations

import time

import torch

from fed.wm import align_client_state, moe_prefixes
from utils.utils import apply_model_state


class FedAvgWM:
    """FedAvg whose client updates are permuted into the global expert slots."""

    def __init__(self, cfg, model: torch.nn.Module):
        self.cfg = cfg
        self.prefixes = moe_prefixes(model.state_dict())
        self.mode = str(getattr(cfg, "wm_mode", "match"))
        if self.mode not in {"match", "identity"}:
            raise ValueError(f"wm_mode must be 'match' or 'identity', got {self.mode!r}")
        self.last_stats: dict = {}

    @torch.no_grad()
    def aggregate(self, server, res_clients: dict) -> None:
        selected = res_clients["selected_clients"]
        models = res_clients["models"]
        weights = [float(server.cfg.rho[client_id]) for client_id in selected]
        total_weight = sum(weights)
        if total_weight <= 0:
            raise ValueError("FedAvg requires at least one training sample.")
        server_lr = float(self.cfg.server_lr)
        current = server.state

        accumulate = {
            "expert_perm_total": 0,
            "expert_perm_nonidentity": 0,
            "hidden_unit_total": 0,
            "hidden_unit_moved": 0,
            "hidden_expert_total": 0,
            "hidden_expert_nonidentity": 0,
            "hungarian_solves": 0,
        }

        match_start = time.perf_counter()
        delta: dict[str, torch.Tensor] = {}
        for client_id, weight in zip(selected, weights, strict=True):
            aligned_moe, stats = align_client_state(
                current, models[client_id], self.prefixes, self.mode
            )
            for key, value in stats.items():
                if key in accumulate:
                    accumulate[key] += int(value)
            alpha = weight / total_weight
            client_state = models[client_id]
            for name, cur in current.items():
                if not cur.is_floating_point():
                    continue
                # MoE tensors come from the aligned copy; everything else is the raw upload.
                source = aligned_moe.get(name)
                if source is None:
                    source = client_state[name]
                step = source.to(cur.dtype) - cur
                if name in delta:
                    delta[name].add_(step, alpha=alpha)
                else:
                    delta[name] = step.mul(alpha)
        match_elapsed = time.perf_counter() - match_start

        next_state = {}
        for name, cur in current.items():
            if not cur.is_floating_point():
                next_state[name] = cur
            else:
                next_state[name] = cur + server_lr * delta[name]

        apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()

        self.last_stats = {
            "wm_mode": self.mode,
            "wm_match_time_s": float(match_elapsed),
            "wm_clients": len(selected),
            "wm_moe_layers": len(self.prefixes),
            **accumulate,
        }
        server.last_wm_stats = self.last_stats
