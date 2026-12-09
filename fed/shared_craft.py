"""Shared-parameter CRAFT aggregation: the mirror image of :mod:`fed.expert_craft`.

Aggregation rule:

  * the 44 shared CRAFT layer groups (router, attention, LayerNorm, patch
    embedding, CLS token, position embedding, classifier -> 3,197,462
    parameters) are aggregated with the original CRAFT projection solver and
    server step ``cfg.server_lr`` (0.1 in the paper-reproduction runs);
  * the 24 expert FFN groups (12 experts x fc1/fc2 -> 6,306,816 parameters) are
    aggregated with sample-count weighted FedAvg and server step
    ``cfg.shared_server_lr`` (1.0).

Both parts are computed from the same round-start global model and the same
client uploads, then written back in a single pass, exactly like
:class:`fed.expert_craft.ExpertCRAFT` but with the two halves swapped. The
grouping, solver, history handling and zero-update filtering all come from
:class:`fed.craft.CRAFT`.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

import torch

from fed.craft import CRAFT
from utils.utils import apply_model_state, get_logger

# Names of the expert feed-forward parameters that must go through plain FedAvg.
EXPERT_PARAM_PATTERN = re.compile(
    r"^blocks\.\d+\.ffn\.experts\.\d+\.fc[12]\.(?:weight|bias)$"
)


class SharedCRAFT(CRAFT):
    """CRAFT on every non-expert tensor, sample-weighted FedAvg on the experts."""

    def __init__(self, cfg, model: torch.nn.Module):
        """Build the CRAFT layer groups and split them into shared/expert sets."""
        super().__init__(cfg, model)
        # server_lr (0.1) drives the CRAFT shared part; shared_server_lr (1.0)
        # keeps the FedAvg step used by the expert part.
        self.craft_step_size = float(getattr(cfg, "server_lr", 0.1))
        self.expert_step_size = float(getattr(cfg, "shared_server_lr", 1.0))
        # History is kept per shared group instead of one flat vector.
        self.previous_aggregate_update = None
        self.previous_shared_updates: Dict[str, torch.Tensor] = {}
        self._build_groups()
        self._log_group_summary()

    # ------------------------------------------------------------------ setup
    def _build_groups(self) -> None:
        """Attach names/specs to every CRAFT group and select the shared groups."""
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
        if not self.shared_group_ids:
            raise ValueError("No shared parameter groups were found for shared_craft.")

        self.expert_names = set()
        for group_id in self.expert_group_ids:
            self.expert_names.update(self.groups[group_id]["names"])

        total = sum(g["numel"] for g in self.groups)
        if total != self.flat_update_size:
            raise ValueError("CRAFT groups do not cover the full flattened state.")
        self.total_numel = total
        self.expert_numel = sum(self.groups[i]["numel"] for i in self.expert_group_ids)
        self.shared_numel = total - self.expert_numel

    # -------------------------------------------------------------- aggregate
    def aggregate(self, server, res_clients: dict) -> None:
        """Aggregate shared parameters with CRAFT and expert ones with FedAvg."""
        selected_client_ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        current_state = server.state
        client_state_by_id = res_clients["models"]
        device = next(server.model.parameters()).device

        missing = [cid for cid in selected_client_ids if cid not in client_state_by_id]
        if missing:
            raise KeyError(f"Missing local model states for clients: {missing}")

        # Expert parameters: sample-count weighted FedAvg with step 1.0.
        next_state = self._expert_fedavg_state(
            current_state=current_state,
            client_state_by_id=client_state_by_id,
            selected_client_ids=selected_client_ids,
        )

        # Shared parameters: original CRAFT solver, one group at a time so the
        # peak GPU footprint stays at a single group instead of the full model.
        next_history: Dict[str, torch.Tensor] = {}
        for group_id in self.shared_group_ids:
            group = self.groups[group_id]
            group_client_updates = self._stack_group_updates(
                group=group,
                client_state_by_id=client_state_by_id,
                current_state=current_state,
                selected_client_ids=selected_client_ids,
                device=device,
            )
            selected_client_weights = self._make_selected_client_weights(
                all_client_weights=server.cfg.rho,
                selected_client_ids=selected_client_ids,
                like=group_client_updates,
            )
            previous_layer_update = self.previous_shared_updates.get(group["key"])
            layer_update = self._solve_layer_group_update(
                layer_client_updates=group_client_updates,
                selected_client_weights=selected_client_weights,
                previous_layer_update=previous_layer_update,
            )
            del group_client_updates
            next_history[group["key"]] = layer_update.detach().clone()

            cursor = 0
            for name, shape, numel in group["specs"]:
                block = layer_update[cursor : cursor + numel].view(shape)
                cursor += numel
                target = current_state[name]
                scaled = (self.craft_step_size * block).to(target.device)
                next_state[name] = target - scaled

        self.previous_shared_updates = next_history

        apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()

    @torch.no_grad()
    def _expert_fedavg_state(
        self,
        current_state: Dict[str, torch.Tensor],
        client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
        selected_client_ids: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """Sample-weighted FedAvg update for every expert tensor."""
        selected = list(selected_client_ids)
        weights = [float(self.cfg.rho[client_id]) for client_id in selected]
        total_weight = sum(weights)
        if total_weight <= 0:
            raise ValueError("FedAvg requires at least one training sample.")

        if not self.expert_names:
            return {name: tensor.detach().clone() for name, tensor in current_state.items()}

        next_state: Dict[str, torch.Tensor] = {}
        for name, current in current_state.items():
            if not current.is_floating_point() or name not in self.expert_names:
                next_state[name] = current
                continue
            update = torch.zeros_like(current)
            for client_id, weight in zip(selected, weights, strict=True):
                update.add_(client_state_by_id[client_id][name] - current, alpha=weight / total_weight)
            next_state[name] = current + self.expert_step_size * update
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
        lines = ["==== shared_craft parameter split ===="]
        lines.append(
            f"total parameters: {self.total_numel:,} | CRAFT layer groups: {len(self.groups)}"
        )
        lines.append(
            f"shared groups: {len(self.shared_group_ids)} ({self.shared_numel:,} params, "
            f"CRAFT server step {self.craft_step_size:g}) | expert groups: "
            f"{len(self.expert_group_ids)} ({self.expert_numel:,} params, "
            f"FedAvg server step {self.expert_step_size:g})"
        )
        for group in self.groups:
            tag = "FedAvg" if group["is_expert"] else "CRAFT"
            lines.append(f"  [{tag:>6s}] {group['key']:<44s} {group['numel']:>10,d}")
        router_keys = [g["key"] for g in self.groups if g["key"].endswith(".ffn.router")]
        if router_keys:
            lines.append(
                "router groups (now under CRAFT): "
                + ", ".join(router_keys)
                + " | router in CRAFT set: "
                + str(
                    all(
                        not self.groups[i]["is_expert"]
                        for i in range(len(self.groups))
                        if self.groups[i]["key"].endswith(".ffn.router")
                    )
                )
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
