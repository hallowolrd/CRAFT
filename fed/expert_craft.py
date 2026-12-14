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
and the zero-update handling are reused from :class:`fed.craft.CRAFT`.
"""

from __future__ import annotations

import csv
import math
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from fed.client import resolve_expert_rho_mode, resolve_expert_strength_weight
from fed.craft import CRAFT
from fed.expert_strength import compute_strength_scales
from utils.utils import apply_model_state, get_logger

# Names of the expert feed-forward parameters that must be aggregated by CRAFT.
EXPERT_PARAM_PATTERN = re.compile(
    r"^blocks\.\d+\.ffn\.experts\.\d+\.fc[12]\.(?:weight|bias)$"
)

# Group key of one expert linear layer, e.g. "blocks.1.ffn.experts.0.fc1".
EXPERT_GROUP_KEY_PATTERN = re.compile(
    r"^blocks\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\.fc[12]$"
)


def parse_expert_group_key(group_key: str) -> tuple:
    """Return ``(block_index, expert_index)`` encoded in an expert group key."""
    match = EXPERT_GROUP_KEY_PATTERN.match(group_key)
    if match is None:
        raise ValueError(f"Not an expert group key: {group_key}")
    return int(match.group("layer")), int(match.group("expert"))


class ExpertCRAFT(CRAFT):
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
        self.expert_rho_mode = resolve_expert_rho_mode(cfg)
        # Zero is the original aggregation path (no additional arithmetic).
        self.expert_strength_power = float(getattr(cfg, "expert_strength_power", 0.0))
        if not math.isfinite(self.expert_strength_power) or not 0 <= self.expert_strength_power <= 1:
            raise ValueError("expert_strength_power must be in [0, 1].")
        # Weighting of the strength estimate itself; independent of the rho mode,
        # so the CRAFT alignment target is never changed by this switch.
        self.expert_strength_weight = resolve_expert_strength_weight(cfg)
        if self.expert_strength_power > 0 and getattr(cfg, "alg", "expert_craft") != "expert_craft":
            raise ValueError("Expert strength calibration is only supported for expert_craft.")
        self._strength_round = 0
        # Diagnostics for the activation variant.
        self._activation_rounds = 0
        self._activation_zero_weight_groups = 0
        # Anomaly counters of the strength estimate (zero activation with a
        # nonzero expert update, or an expert nobody activated).
        self._strength_fallback_weights = 0
        self._strength_zero_weight_experts = 0
        self._strength_zero_energy_layers = 0
        self._build_groups()
        self._log_group_summary()
        self.comprehensive = None
        if bool(getattr(cfg, "comprehensive_diagnostics", False)):
            from fed.comprehensive_diagnostics import ComprehensiveDiagnostics
            self.comprehensive = ComprehensiveDiagnostics(cfg, self)

    # ------------------------------------------------------------------ setup
    def _build_groups(self) -> None:
        """Attach names/specs to every CRAFT group and select the expert groups."""
        offsets = []
        cursor = 0
        for spec in self.state_specs:
            offsets.append((spec.name, tuple(spec.shape), int(spec.numel), cursor))
            cursor += spec.numel
        if cursor != self.flat_update_size:
            raise ValueError("Flattened state size does not match the state specs.")

        self.groups: List[dict] = []
        for layer_slice in self.layer_group_slices:
            specs = [
                (name, shape, numel)
                for name, shape, numel, start in offsets
                if start >= layer_slice.start and start + numel <= layer_slice.stop
            ]
            if not specs:
                raise ValueError("CRAFT produced an empty layer group.")
            names = [spec[0] for spec in specs]
            key = names[0]
            if key.endswith((".weight", ".bias")):
                key = key.rsplit(".", 1)[0]
            is_expert = all(EXPERT_PARAM_PATTERN.match(name) for name in names)
            self.groups.append(
                {
                    "key": key,
                    "names": names,
                    "specs": specs,
                    "slice": layer_slice,
                    "numel": int(layer_slice.stop - layer_slice.start),
                    "is_expert": bool(is_expert),
                }
            )

        self.expert_group_ids = [i for i, g in enumerate(self.groups) if g["is_expert"]]
        self.shared_group_ids = [i for i, g in enumerate(self.groups) if not g["is_expert"]]
        if not self.expert_group_ids:
            raise ValueError("No expert parameter groups were found for expert_craft.")

        self.expert_names = set()
        for group_id in self.expert_group_ids:
            self.expert_names.update(self.groups[group_id]["names"])

        # Layout of the compact expert-only update vector used by the solver.
        self.expert_specs: List[tuple] = []
        self.expert_group_sub_slices: List[tuple] = []
        cursor = 0
        for group_id in self.expert_group_ids:
            self.expert_specs.extend(self.groups[group_id]["specs"])
            width = self.groups[group_id]["numel"]
            self.expert_group_sub_slices.append((group_id, slice(cursor, cursor + width)))
            cursor += width
        self.expert_flat_size = cursor

        total = sum(g["numel"] for g in self.groups)
        expert_total = sum(self.groups[i]["numel"] for i in self.expert_group_ids)
        if total != self.flat_update_size:
            raise ValueError("CRAFT groups do not cover the full flattened state.")
        if expert_total != self.expert_flat_size:
            raise ValueError("Expert group widths are inconsistent.")
        self.total_numel = total
        self.expert_numel = expert_total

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

        # Two independent consumers read this round's per-expert token counts:
        # the CRAFT rho source (``expert_rho_mode``) and the optional
        # activation-weighted strength estimate (``expert_strength_weight``).
        # Only the rho source may change the solver input.
        token_counts = None
        needs_counts = (
            self.expert_rho_mode == "activation_count"
            or self._strength_uses_activation_counts()
        )
        if needs_counts:
            token_counts = res_clients.get("expert_token_counts")
            if token_counts is None:
                raise KeyError(
                    "activation-count weighted expert updates require "
                    "res_clients['expert_token_counts'] from the client pass."
                )
            absent = [cid for cid in selected_client_ids if cid not in token_counts]
            if absent:
                raise KeyError(f"Missing expert token counts for clients: {absent}")
            if self.expert_rho_mode == "activation_count":
                self._activation_rounds += 1
        rho_token_counts = token_counts if self.expert_rho_mode == "activation_count" else None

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
        previous_history = dict(self.previous_expert_updates)
        if self.diagnostics is not None:
            round_t = res_clients.get("round")
            if round_t is None:
                round_t = getattr(self, "_diag_fallback_round", 0) + 1
                self._diag_fallback_round = int(round_t)
            self.diagnostic_round = int(round_t)
        dispatch_counts = res_clients.get("expert_token_counts")
        calibrate = self.expert_strength_power > 0
        raw_group_norms = {}
        if self.comprehensive is not None:
            self.comprehensive.begin(res_clients, selected_client_ids)
        for group_id in self.expert_group_ids:
            group = self.groups[group_id]
            group_client_updates = self._stack_group_updates(
                group=group,
                client_state_by_id=client_state_by_id,
                current_state=current_state,
                selected_client_ids=selected_client_ids,
                device=device,
            )
            if calibrate:
                raw_group_norms[group["key"]] = torch.linalg.vector_norm(
                    group_client_updates, dim=1
                ).detach()
            if rho_token_counts is None:
                selected_client_weights = self._make_selected_client_weights(
                    all_client_weights=server.cfg.rho,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                )
            else:
                selected_client_weights = self._activation_client_weights(
                    group_key=group["key"],
                    token_counts=rho_token_counts,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                )
            previous_layer_update = self.previous_expert_updates.get(group["key"])
            geometry = {} if self.comprehensive is not None else None
            layer_update = self._solve_layer_group_update(
                layer_client_updates=group_client_updates,
                selected_client_weights=selected_client_weights,
                previous_layer_update=previous_layer_update,
                group_key=group["key"],
                group_meta=self._diagnostic_group_meta(group["key"]),
                client_ids=selected_client_ids,
                activation_counts=self._group_activation_counts(group["key"], dispatch_counts, selected_client_ids),
                geometry_out=geometry,
            )
            if self.comprehensive is not None:
                self.comprehensive.group(group, group_client_updates, selected_client_weights,
                                         previous_layer_update, layer_update, geometry, current_state)
            del group_client_updates
            next_history[group["key"]] = layer_update.detach().clone()

            if calibrate:
                # Wait until all experts are solved. Cache the original CRAFT
                # vector for the next reference direction, not the scaled step.
                continue

            cursor = 0
            for name, shape, numel in group["specs"]:
                block = layer_update[cursor : cursor + numel].view(shape)
                cursor += numel
                target = current_state[name]
                scaled = (self.expert_step_size * block).to(target.device)
                next_state[name] = target - scaled

        if calibrate:
            self._apply_strength_calibration(
                current_state, next_state, next_history, raw_group_norms,
                selected_client_ids, res_clients.get("round"), token_counts,
            )

        self.previous_expert_updates = next_history

        if self.diagnostics is not None:
            self._record_expert_concat_diagnostics(
                current_state=current_state,
                client_state_by_id=client_state_by_id,
                selected_client_ids=selected_client_ids,
                previous_history=previous_history,
                device=device,
                server=server,
            )
            self.diagnostics.end_round(
                self.diagnostic_round, route_counts=res_clients.get("expert_class_counts")
            )

        if rho_token_counts is not None:
            self._log_activation_summary(rho_token_counts, selected_client_ids)

        if self.comprehensive is not None:
            self.comprehensive.finish(server, current_state, next_state)
        apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()

    def _strength_uses_activation_counts(self) -> bool:
        """Return True when the strength estimate is weighted by token counts."""
        return (
            self.expert_strength_power > 0
            and self.expert_strength_weight == "activation_count"
        )

    def _activation_strength_weights(
        self,
        layer_index: int,
        expert_ids: Sequence[int],
        token_counts,
        selected_client_ids: Sequence[int],
    ) -> "np.ndarray":
        """Per-expert token counts of one MoE layer, shape ``[clients, experts]``.

        Each expert is normalised on its own inside ``compute_strength_scales``,
        so a client that never routed here simply does not vote for that expert.
        """
        counts = np.zeros((len(selected_client_ids), len(expert_ids)), dtype=np.float64)
        for row, client_id in enumerate(selected_client_ids):
            per_client = token_counts.get(int(client_id))
            layer_counts = None if per_client is None else per_client.get(int(layer_index))
            if layer_counts is None:
                raise KeyError(
                    f"Client {client_id} reported no expert counts for block {layer_index}."
                )
            for column, expert in enumerate(expert_ids):
                if expert < len(layer_counts):
                    counts[row, column] = float(layer_counts[expert])
        return counts

    @torch.no_grad()
    def _apply_strength_calibration(
        self, current_state, next_state, solved_groups, raw_group_norms,
        selected_client_ids, round_t, token_counts=None,
    ) -> None:
        """Redistribute same-layer energy using full-expert relative norms."""
        by_layer = {}
        for group_id in self.expert_group_ids:
            group = self.groups[group_id]
            layer, expert = parse_expert_group_key(group["key"])
            by_layer.setdefault(layer, {}).setdefault(expert, []).append(group)

        sample_weights = [float(self.cfg.rho[cid]) for cid in selected_client_ids]
        use_activation = self.expert_strength_weight == "activation_count"
        if use_activation and token_counts is None:
            raise KeyError(
                "expert_strength_weight=activation_count needs this round's "
                "expert token counts."
            )
        round_index = self._strength_round if round_t is None else int(round_t)
        records = []
        summary_rows = []
        for layer, experts in sorted(by_layer.items()):
            expert_ids = sorted(experts)
            # Concatenated fc1/fc2 (including biases) norm, without creating
            # a second client update matrix or doing another CRAFT solve.
            local_norms = torch.stack([
                torch.linalg.vector_norm(
                    torch.stack([raw_group_norms[g["key"]] for g in experts[e]], dim=0),
                    dim=0,
                )
                for e in expert_ids
            ], dim=1).cpu().numpy()
            solved_norms = torch.stack([
                torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(solved_groups[g["key"]])
                    for g in experts[e]
                ]))
                for e in expert_ids
            ]).cpu().numpy()

            if use_activation:
                weights = self._activation_strength_weights(
                    layer, expert_ids, token_counts, selected_client_ids
                )
                # A client that moved an expert but routed no token to it falls
                # back to its sample count.
                fallback = sample_weights
            else:
                weights = sample_weights
                fallback = None
            stats = {}
            strength, scales = compute_strength_scales(
                local_norms, solved_norms, weights, self.expert_strength_power,
                fallback_weights=fallback, stats=stats,
            )
            self._strength_fallback_weights += int(stats.get("fallback_weights", 0))
            self._strength_zero_weight_experts += int(stats.get("zero_weight_experts", 0))

            for idx, expert in enumerate(expert_ids):
                scale = float(scales[idx])
                for group in experts[expert]:
                    layer_update = solved_groups[group["key"]]
                    cursor = 0
                    for name, shape, numel in group["specs"]:
                        block = layer_update[cursor : cursor + numel].view(shape)
                        cursor += numel
                        target = current_state[name]
                        scaled = (self.expert_step_size * scale * block).to(target.device)
                        next_state[name] = target - scaled

                norm = float(solved_norms[idx])
                records.append((
                    round_index, layer + 1, expert, self.expert_strength_weight,
                    self.expert_strength_power, float(strength[idx]), scale,
                    norm, scale * norm,
                    int(stats.get("fallback_weights", 0)),
                    int(float(strength[idx]) == 0.0),
                ))

            energy_before = float(np.sum(solved_norms ** 2))
            energy_after = float(np.sum((scales * solved_norms) ** 2))
            ratio = energy_after / energy_before if energy_before > 0 else 1.0
            if not np.isfinite(ratio):
                self._strength_zero_energy_layers += 1
                ratio = 1.0
            summary_rows.append((
                round_index, layer + 1, energy_before, energy_after, ratio,
                int(stats.get("fallback_weights", 0)),
                int(stats.get("zero_weight_experts", 0)),
                int(stats.get("zero_update_experts", 0)),
            ))
        self._strength_round += 1

        # Compact diagnostics: 12 rows/round plus one row per layer, both
        # independent of the full CRAFT diagnostics.
        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            self._append_records(
                os.path.join(dir_res, "expert_strength.csv"),
                [
                    "round", "block", "expert", "weight_mode", "power",
                    "relative_strength", "scale", "craft_norm", "calibrated_norm",
                    "fallback_weight_clients", "zero_strength",
                ],
                records,
            )
            self._append_records(
                os.path.join(dir_res, "expert_strength_summary.csv"),
                [
                    "round", "block", "energy_before", "energy_after", "energy_ratio",
                    "fallback_weight_clients", "zero_weight_experts", "zero_update_experts",
                ],
                summary_rows,
            )

        every = int(getattr(self.cfg, "save_freq", 25) or 25)
        if every > 0 and (round_index == 0 or (round_index + 1) % every == 0):
            self._log_strength_summary(round_index)

    def _append_records(self, path, header, rows) -> None:
        """Append ``rows`` to a CSV, writing ``header`` for a fresh file."""
        if not rows:
            return
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(header)
            writer.writerows(rows)

    def _log_strength_summary(self, round_index: int) -> None:
        """Log the cumulative calibration anomalies (one line per save_freq)."""
        line = (
            f"[strength] round {round_index:>4d} | weight {self.expert_strength_weight} | "
            f"power {self.expert_strength_power:g} | fallback weights "
            f"{self._strength_fallback_weights} | zero-strength experts "
            f"{self._strength_zero_weight_experts} | zero-energy layers "
            f"{self._strength_zero_energy_layers}"
        )
        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            try:
                get_logger(dir_res).info(line)
                return
            except OSError:
                pass
        print(line, flush=True)

    def _diagnostic_group_meta(self, group_key: str) -> tuple:
        """Map an expert group key to ``(block_number, expert, tensor_name)``."""
        layer_index, expert_index = parse_expert_group_key(group_key)
        tensor_name = "fc1" if group_key.endswith("fc1") else "fc2"
        return int(layer_index) + 1, int(expert_index), tensor_name

    def _group_activation_counts(
        self,
        group_key: str,
        dispatch_counts,
        selected_client_ids: Sequence[int],
    ):
        """Per-client token counts this expert received, in selection order."""
        if not dispatch_counts:
            return None
        layer_index, expert_index = parse_expert_group_key(group_key)
        counts = []
        for client_id in selected_client_ids:
            layer = (dispatch_counts.get(int(client_id)) or {}).get(layer_index)
            counts.append(int(layer[expert_index]) if layer is not None else 0)
        return counts

    def _record_expert_concat_diagnostics(
        self,
        current_state,
        client_state_by_id,
        selected_client_ids: Sequence[int],
        previous_history: Dict[str, torch.Tensor],
        device,
        server,
    ) -> None:
        """Counterfactual expert-level geometry: ``fc1``+``fc2`` as one matrix.

        This is *not* what CRAFT solved (it solves the two tensors apart); it is
        reported as a separate variant so the two granularities can be compared.
        """
        by_expert: Dict[tuple, List[int]] = {}
        for group_id in self.expert_group_ids:
            layer_index, expert_index = parse_expert_group_key(self.groups[group_id]["key"])
            by_expert.setdefault((layer_index, expert_index), []).append(group_id)

        weights = self._make_selected_client_weights(
            all_client_weights=server.cfg.rho,
            selected_client_ids=selected_client_ids,
            like=torch.zeros(1, device=device),
        )
        for (layer_index, expert_index), group_ids in sorted(by_expert.items()):
            matrices = [
                self._stack_group_updates(
                    group=self.groups[group_id],
                    client_state_by_id=client_state_by_id,
                    current_state=current_state,
                    selected_client_ids=selected_client_ids,
                    device=device,
                )
                for group_id in group_ids
            ]
            if len(matrices) == 1:
                raw = matrices[0]
            else:
                raw = torch.cat(matrices, dim=1)
            del matrices

            keys = [self.groups[group_id]["key"] for group_id in group_ids]
            previous_parts = [previous_history.get(key) for key in keys]
            if any(part is None for part in previous_parts):
                history = torch.zeros(raw.shape[1], device=raw.device, dtype=raw.dtype)
            else:
                history = torch.cat([part.to(raw.device, dtype=raw.dtype) for part in previous_parts])
                norm = torch.linalg.vector_norm(history)
                history = history / norm if norm > 0 else torch.zeros_like(history)

            self.diagnostics.record_expert_concat(
                round_t=int(self.diagnostic_round),
                block=int(layer_index) + 1,
                expert=int(expert_index),
                raw_updates=raw,
                history=history,
                weights=weights,
            )
            del raw

    def _activation_client_weights(
        self,
        group_key: str,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
        like: torch.Tensor,
    ) -> torch.Tensor:
        """Per-group rho built from this round's token dispatch counts.

        The counts are raw dispatch totals, so both the client's image count and
        its routing preference for this expert are reflected. The solver applies
        its usual non-zero-update filter and re-normalises over that subset, so
        the result matches ``train_images / sum over V`` for the sample variant.
        """
        block_index, expert_index = parse_expert_group_key(group_key)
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
            # The solver falls back to uniform weights; count it so the run log
            # shows how often the activation target degenerates.
            self._activation_zero_weight_groups += 1
        return self._normalize_client_weights(weights)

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

        sample_raw = [float(self.cfg.rho[client_id]) for client_id in selected_client_ids]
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
                log = get_logger(dir_res)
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
        selected = list(selected_client_ids)
        weights = [float(self.cfg.rho[client_id]) for client_id in selected]
        total_weight = sum(weights)
        if total_weight <= 0:
            raise ValueError("FedAvg requires at least one training sample.")

        next_state: Dict[str, torch.Tensor] = {}
        for name, current in current_state.items():
            if not current.is_floating_point() or name in self.expert_names:
                next_state[name] = current
                continue
            update = torch.zeros_like(current)
            for client_id, weight in zip(selected, weights, strict=True):
                update.add_(client_state_by_id[client_id][name] - current, alpha=weight / total_weight)
            next_state[name] = current + self.shared_step_size * update
        return next_state

    def _stack_group_updates(
        self,
        group: dict,
        client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
        current_state: Dict[str, torch.Tensor],
        selected_client_ids: Sequence[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Build one row per client holding the deltas of a single CRAFT group."""
        rows = []
        for client_id in selected_client_ids:
            client_state = client_state_by_id[client_id]
            chunks = []
            for name, _shape, _numel in group["specs"]:
                global_tensor = current_state[name].to(device)
                client_tensor = client_state[name].to(device)
                chunks.append((global_tensor - client_tensor).reshape(-1))
            rows.append(torch.cat(chunks))
        return torch.stack(rows, dim=0)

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
        lines.append(f"expert strength power: {self.expert_strength_power:g}")
        lines.append(f"expert strength weight: {self.expert_strength_weight}")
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
                log = get_logger(dir_res)
                for line in lines:
                    log.info(line)
                return
            except OSError:
                pass
        for line in lines:
            print(line, flush=True)


def expert_group_keys(model: torch.nn.Module) -> List[str]:
    """Return the expected expert group keys of ``model`` in state-dict order."""
    keys = []
    for name, tensor in model.state_dict().items():
        if EXPERT_PARAM_PATTERN.match(name) and name.endswith((".weight", ".bias")):
            key = name.rsplit(".", 1)[0]
            if key not in keys:
                keys.append(key)
    return keys

