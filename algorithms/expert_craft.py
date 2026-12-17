"""Expert-only CRAFT aggregation for the SwitchViT transfer experiment (B group).

Aggregation rule:

  * the 12 expert FFNs (blocks 2/4/6 x 4 experts, each contributing ``fc1`` and
    ``fc2`` weight/bias -> 24 CRAFT layer groups, 6,306,816 parameters) are
    aggregated with the original CRAFT solver and server step 0.1;
  * every other tensor (router, attention, dense FFN, LayerNorm, patch
    embedding, CLS token, position embedding, classifier) is aggregated with
    sample-count weighted FedAvg and server step 1.0.

Both parts are computed from the same round-start global model and the same
client uploads, then written back into the global model in a single pass.
The CRAFT layer grouping, the projection solver, the previous-update history
and the zero-update handling are provided by :class:`base.CRAFTBase`.
"""

from __future__ import annotations

import base
import torch
from typing import Dict, List, Optional, Sequence

ALGORITHM_NAME = "expert_craft"


class ExpertCRAFT(base.CRAFTBase):
    """CRAFT on the MoE expert FFNs, sample-weighted FedAvg everywhere else."""

    def __init__(self, cfg, model: torch.nn.Module):
        """Build the CRAFT layer groups and split them into expert/shared sets."""
        super().__init__(cfg, model)
        # Server steps: the CLI --server_lr (0.1) drives the CRAFT expert part,
        # while the shared part keeps the FedAvg step (1.0) used by the A group.
        self.expert_step_size = float(getattr(cfg, "server_lr", 0.1))
        self.shared_step_size = float(getattr(cfg, "shared_server_lr", 1.0))
        # The history is kept per expert group instead of as one flat vector.
        self.previous_aggregate_update = None
        self.previous_expert_updates: Dict[str, torch.Tensor] = {}
        # rho source for the 24 expert groups: "sample_count" (train images) or
        # "activation_count" (tokens dispatched to that layer/expert this round).
        self.expert_rho_mode = base.resolve_expert_rho_mode(cfg)
        # Counters for the activation rho variant logs.
        self._activation_rounds = 0
        self._activation_zero_weight_groups = 0
        self._build_groups()
        if not self.expert_group_ids:
            raise ValueError("No expert parameter groups were found for expert_craft.")
        self._log_group_summary()

    # -------------------------------------------------------------- aggregate
    def aggregate(self, server, res_clients: dict) -> None:
        """Aggregate expert parameters with CRAFT and shared ones with FedAvg."""
        selected_client_ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        current_state = server.state
        client_state_by_id = res_clients["models"]
        device = next(server.model.parameters()).device

        missing = [cid for cid in selected_client_ids if cid not in client_state_by_id]
        if missing:
            raise KeyError(f"Missing local model states for clients: {missing}")

        # The CRAFT alignment target can be the per-client sample count, this
        # round's token dispatch counts, or a uniform target; *_unnorm variants
        # keep raw values and skip solver-side normalization.
        normalize_rho = self.expert_rho_mode not in base.UNNORMALIZED_RHO_MODES
        rho_token_counts = None
        if self.expert_rho_mode in base.TOKEN_COUNT_RHO_MODES:
            rho_token_counts = res_clients.get("expert_token_counts")
            if rho_token_counts is None:
                raise KeyError(
                    "activation-count weighted expert updates require "
                    "res_clients['expert_token_counts'] from the client pass."
                )
            absent = [cid for cid in selected_client_ids if cid not in rho_token_counts]
            if absent:
                raise KeyError(f"Missing expert token counts for clients: {absent}")
            self._activation_rounds += 1

        rho_layer_token_totals = None
        if self.expert_rho_mode == "activation_count_unnorm":
            rho_layer_token_totals = self._layer_token_totals(
                rho_token_counts, selected_client_ids
            )

        # Shared parameters: sample-count weighted FedAvg with step 1.0.
        next_state = self._shared_fedavg_state(
            current_state=current_state,
            client_state_by_id=client_state_by_id,
            selected_client_ids=selected_client_ids,
        )

        # Expert parameters: original CRAFT solver on the 24 expert groups.
        # Each group is stacked on its own so peak GPU memory stays at one
        # group (100 x 263,168) instead of the full expert vector.
        next_history: Dict[str, torch.Tensor] = {}
        for group_id in self.expert_group_ids:
            group = self.groups[group_id]
            group_client_updates = self._stack_group_updates(
                group=group,
                client_state_by_id=client_state_by_id,
                current_state=current_state,
                selected_client_ids=selected_client_ids,
                device=device,
            )
            if self.expert_rho_mode == "uniform":
                selected_client_weights = self._make_uniform_client_weights(
                    selected_client_ids,
                    like=group_client_updates,
                )
            elif self.expert_rho_mode == "uniform_unnorm":
                selected_client_weights = self._make_global_uniform_client_weights(
                    selected_client_ids,
                    server.cfg.m,
                    like=group_client_updates,
                )
            elif self.expert_rho_mode == "sample_count_unnorm":
                selected_client_weights = self._make_selected_client_weights(
                    all_client_weights=server.cfg.sample_weights,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=False,
                )
            elif self.expert_rho_mode in (
                "sample_activation_count",
                "sample_activation_count_normalized",
            ):
                sample_share = self._make_selected_client_weights(
                    all_client_weights=server.cfg.sample_weights,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=True,
                )
                activation_share = self._activation_client_weights(
                    group_key=group["key"],
                    token_counts=rho_token_counts,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=True,
                )
                product_weights = sample_share * activation_share
                if self.expert_rho_mode == "sample_activation_count_normalized":
                    selected_client_weights = self._normalize_client_weights(
                        product_weights
                    )
                else:
                    selected_client_weights = product_weights
            elif self.expert_rho_mode in base.TOKEN_COUNT_RHO_MODES:
                layer_token_total = None
                if rho_layer_token_totals is not None:
                    block_index, _ = base.parse_expert_group_key(group["key"])
                    layer_token_total = rho_layer_token_totals.get(block_index, 0.0)
                selected_client_weights = self._activation_client_weights(
                    group_key=group["key"],
                    token_counts=rho_token_counts,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=normalize_rho,
                    layer_token_total=layer_token_total,
                )
            else:
                selected_client_weights = self._make_selected_client_weights(
                    all_client_weights=server.cfg.sample_weights,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                )
            previous_layer_update = self.previous_expert_updates.get(group["key"])
            layer_update = self._solve_layer_group_update(
                layer_client_updates=group_client_updates,
                selected_client_weights=selected_client_weights,
                previous_layer_update=previous_layer_update,
                normalize_weights=normalize_rho,
            )
            del group_client_updates
            next_history[group["key"]] = layer_update.detach().clone()

            cursor = 0
            for name, shape, numel in group["specs"]:
                block = layer_update[cursor : cursor + numel].view(shape)
                cursor += numel
                target = current_state[name]
                scaled = (self.expert_step_size * block).to(target.device)
                next_state[name] = target - scaled

        self.previous_expert_updates = next_history

        if rho_token_counts is not None:
            self._log_activation_summary(rho_token_counts, selected_client_ids)

        base.apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()

    def _layer_token_totals(
        self,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
    ) -> Dict[int, float]:
        """Total dispatched tokens per MoE layer across all experts of selected clients."""
        totals: Dict[int, float] = {}
        for client_id in selected_client_ids:
            for block_index, values in token_counts[client_id].items():
                key = int(block_index)
                totals[key] = totals.get(key, 0.0) + float(sum(values))
        return totals

    def _activation_client_weights(
        self,
        group_key: str,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
        like: torch.Tensor,
        normalize: bool = True,
        layer_token_total: Optional[float] = None,
    ) -> torch.Tensor:
        """Per-group rho built from this round's token dispatch counts.

        The counts are raw dispatch totals, so both the client's image count and
        its routing preference for this expert are reflected. The solver applies
        its usual non-zero-update filter and re-normalises over that subset, so
        the result matches ``train_images / sum over V`` for the sample variant.
        """
        block_index, expert_index = base.parse_expert_group_key(group_key)
        raw_weights = []
        for client_id in selected_client_ids:
            layer_counts = token_counts[client_id].get(block_index)
            if layer_counts is None:
                raise KeyError(
                    f"Client {client_id} reported no expert counts for block {block_index}."
                )
            if expert_index >= len(layer_counts):
                raise ValueError(
                    f"Client {client_id} reported {len(layer_counts)} experts for block "
                    f"{block_index}, cannot index expert {expert_index}."
                )
            raw_weights.append(float(layer_counts[expert_index]))
        weights = like.new_tensor(raw_weights)
        if float(weights.sum()) <= 0:
            # The normalized solver falls back to uniform weights; count it so
            # the run log shows how often the activation target degenerates.
            self._activation_zero_weight_groups += 1
        if normalize:
            return self._normalize_client_weights(weights)
        if layer_token_total is None:
            raise ValueError("activation_count_unnorm requires layer_token_total.")
        total = float(layer_token_total)
        if total <= 0.0:
            return torch.zeros_like(weights)
        return weights / total

    def _log_activation_summary(
        self,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
    ) -> None:
        """Log dispatch totals and activation-vs-sample rho gaps every save_freq rounds."""
        every = int(getattr(self.cfg, "save_freq", 25) or 25)
        if every <= 0:
            return
        # Always log the first round so the routing distribution is visible early.
        if self._activation_rounds != 1 and self._activation_rounds % every != 0:
            return

        sample_raw = [float(self.cfg.sample_weights[client_id]) for client_id in selected_client_ids]
        sample_total = sum(sample_raw)
        sample_rho = (
            [w / sample_total for w in sample_raw]
            if sample_total > 0
            else [1.0 / len(sample_raw)] * len(sample_raw)
        )

        lines = [
            f"==== activation rho | round {self._activation_rounds} ====",
            f"selected clients: {len(selected_client_ids)} | "
            f"zero-weight expert groups so far: {self._activation_zero_weight_groups}",
        ]
        block_indices = sorted(
            {block for client_id in selected_client_ids for block in token_counts[client_id]}
        )
        for block_index in block_indices:
            columns = [
                token_counts[client_id].get(block_index, []) for client_id in selected_client_ids
            ]
            num_experts = max((len(column) for column in columns), default=0)
            totals = [
                sum(column[expert] for column in columns if len(column) > expert)
                for expert in range(num_experts)
            ]
            zero_dispatch = sum(1 for column in columns if not column or sum(column) == 0)
            gaps = []
            for expert in range(num_experts):
                raw = [
                    float(column[expert]) if len(column) > expert else 0.0
                    for column in columns
                ]
                total = sum(raw)
                act_rho = [w / total for w in raw] if total > 0 else sample_rho
                gaps.append(max(abs(a - b) for a, b in zip(act_rho, sample_rho, strict=True)))
            if not gaps:
                lines.append(f"  block {block_index}: no dispatch recorded")
                continue
            lines.append(
                f"  block {block_index}: tokens per expert {totals} | "
                f"zero-dispatch clients {zero_dispatch}/{len(selected_client_ids)} | "
                f"max |activation rho - sample rho| {max(gaps):.4f}"
            )

        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            try:
                log = base.get_logger(dir_res)
                for line in lines:
                    log.info(line)
                return
            except OSError:
                pass
        for line in lines:
            print(line, flush=True)

    @torch.no_grad()
    def _shared_fedavg_state(
        self,
        current_state: Dict[str, torch.Tensor],
        client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
        selected_client_ids: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """Sample-weighted FedAvg update for every non-expert tensor."""
        return base.sample_weighted_fedavg_state(
            current_state=current_state,
            client_state_by_id=client_state_by_id,
            selected_client_ids=selected_client_ids,
            client_weights=self.cfg.sample_weights,
            step=self.shared_step_size,
            skip_names=self.expert_names,
        )

    # ------------------------------------------------------------------- logs
    def summary_lines(self) -> List[str]:
        """Return a human-readable description of the parameter split."""
        lines = ["==== expert_craft parameter split ===="]
        lines.append(
            f"total parameters: {self.total_numel:,} | CRAFT layer groups: {len(self.groups)}"
        )
        lines.append(
            f"expert groups: {len(self.expert_group_ids)} ({self.expert_numel:,} params, "
            f"server step {self.expert_step_size:g}) | shared groups: "
            f"{len(self.shared_group_ids)} ({self.total_numel - self.expert_numel:,} params, "
            f"FedAvg server step {self.shared_step_size:g})"
        )
        lines.append(f"expert rho mode: {self.expert_rho_mode}")
        for group in self.groups:
            tag = "CRAFT" if group["is_expert"] else "FedAvg"
            lines.append(f"  [{tag:>6s}] {group['key']:<44s} {group['numel']:>10,d}")
        router_keys = [g["key"] for g in self.groups if g["key"].endswith(".ffn.router")]
        if router_keys:
            lines.append(
                "router groups (must be FedAvg): "
                + ", ".join(router_keys)
                + " | all shared: "
                + str(all(not self.groups[i]["is_expert"] for i in self.shared_group_ids))
            )
        return lines

    def _log_group_summary(self) -> None:
        """Write the parameter split into the run log (best effort)."""
        lines = self.summary_lines()
        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            try:
                log = base.get_logger(dir_res)
                for line in lines:
                    log.info(line)
                return
            except OSError:
                pass
        for line in lines:
            print(line, flush=True)


def build_aggregator(cfg, model):
    return ExpertCRAFT(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
