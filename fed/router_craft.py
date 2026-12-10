"""Router-level CRAFT variants for the SwitchViT experiment.

Two algorithms share one implementation and differ only in which groups are
solved by the CRAFT projection:

  * ``router_craft``          router CRAFT + expert FedAvg + everything else FedAvg
  * ``router_expert_craft``   router CRAFT + expert CRAFT + everything else FedAvg

In both cases the routers (``blocks.{1,3,5}.ffn.router`` weight/bias, 3,084
parameters in total) leave the shared set and are solved by the CRAFT solver
with the CRAFT-side server step (``--server_lr``, 0.1 by default). Attention,
LayerNorm, patch embedding, the dense FFNs of blocks 0/2/4, the final norm and
the classifier stay on sample-count weighted FedAvg with ``--shared_server_lr``.

``fed.expert_craft`` already emits each router as its own CRAFT layer group, so
this module only re-tags those three groups and routes them through the solver;
the parameter partition itself is inherited unchanged.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence

import torch

from fed.expert_craft import ExpertCRAFT
from utils.utils import apply_model_state

# Group key of one router linear layer, e.g. "blocks.1.ffn.router".
ROUTER_GROUP_PATTERN = re.compile(r"\.router$")


class _RouterCRAFTBase(ExpertCRAFT):
    """Shared machinery; subclasses pick which groups CRAFT handles."""

    name = "router_craft"
    expert_use_craft = False
    router_use_craft = True

    # ------------------------------------------------------------------ setup
    def _build_groups(self) -> None:
        """Re-tag the router groups produced by ``ExpertCRAFT`` as CRAFT groups."""
        super()._build_groups()

        router_ids = [
            group_id
            for group_id, group in enumerate(self.groups)
            if ROUTER_GROUP_PATTERN.search(group["key"])
        ]
        if not router_ids:
            raise ValueError(
                "No router groups were found in the CRAFT layer split, so router CRAFT "
                "cannot be applied."
            )
        self.router_group_ids = router_ids
        router_set = set(router_ids)

        # Routers leave the shared FedAvg set; everything else stays there.
        self.shared_group_ids = [
            group_id for group_id in self.shared_group_ids if group_id not in router_set
        ]

        craft_ids: List[int] = list(router_ids) if self.router_use_craft else []
        if self.expert_use_craft:
            craft_ids.extend(self.expert_group_ids)
        self.craft_group_ids = sorted(craft_ids)

        self.craft_names = set()
        for group_id in self.craft_group_ids:
            self.craft_names.update(self.groups[group_id]["names"])
        self.craft_numel = sum(self.groups[group_id]["numel"] for group_id in self.craft_group_ids)
        self.router_numel = sum(self.groups[group_id]["numel"] for group_id in router_ids)

        # Router weights are tiny (1,028 per block) but they decide routing, so
        # they follow the expert CRAFT step unless the caller overrides it.
        expert_step = float(getattr(self.cfg, "server_lr", 0.1))
        self.expert_step_size = expert_step
        router_lr = getattr(self.cfg, "router_server_lr", None)
        self.router_step_size = float(router_lr) if router_lr is not None else expert_step

        self.previous_craft_updates: Dict[str, torch.Tensor] = {}

    # -------------------------------------------------------------- aggregate
    def aggregate(self, server, res_clients: dict) -> None:
        """Aggregate CRAFT groups with the solver and the rest with FedAvg."""
        selected_client_ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        current_state = server.state
        client_state_by_id = res_clients["models"]
        device = next(server.model.parameters()).device

        missing = [cid for cid in selected_client_ids if cid not in client_state_by_id]
        if missing:
            raise KeyError(f"Missing local model states for clients: {missing}")

        next_state = self._fedavg_state(
            current_state=current_state,
            client_state_by_id=client_state_by_id,
            selected_client_ids=selected_client_ids,
        )

        router_set = set(self.router_group_ids)
        next_history: Dict[str, torch.Tensor] = {}
        for group_id in self.craft_group_ids:
            group = self.groups[group_id]
            group_client_updates = self._stack_group_updates(
                group=group,
                client_state_by_id=client_state_by_id,
                current_state=current_state,
                selected_client_ids=selected_client_ids,
                device=device,
            )
            selected_client_weights = self._make_selected_client_weights(
                all_client_weights=self.cfg.rho,
                selected_client_ids=selected_client_ids,
                like=group_client_updates,
            )
            layer_update = self._solve_layer_group_update(
                layer_client_updates=group_client_updates,
                selected_client_weights=selected_client_weights,
                previous_layer_update=self.previous_craft_updates.get(group["key"]),
            )
            del group_client_updates
            next_history[group["key"]] = layer_update.detach().clone()

            step = self.router_step_size if group_id in router_set else self.expert_step_size
            cursor = 0
            for name, shape, numel in group["specs"]:
                block = layer_update[cursor : cursor + numel].view(shape)
                cursor += numel
                target = current_state[name]
                next_state[name] = target - (step * block).to(target.device)

        self.previous_craft_updates = next_history
        apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()

    @torch.no_grad()
    def _fedavg_state(
        self,
        current_state: Dict[str, torch.Tensor],
        client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
        selected_client_ids: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """Sample-weighted FedAvg for every tensor that CRAFT does not own."""
        selected = list(selected_client_ids)
        weights = [float(self.cfg.rho[client_id]) for client_id in selected]
        total_weight = sum(weights)
        if total_weight <= 0:
            raise ValueError("FedAvg requires at least one training sample.")

        next_state: Dict[str, torch.Tensor] = {}
        for name, current in current_state.items():
            if not current.is_floating_point() or name in self.craft_names:
                next_state[name] = current
                continue
            update = torch.zeros_like(current)
            for client_id, weight in zip(selected, weights, strict=True):
                update.add_(client_state_by_id[client_id][name] - current, alpha=weight / total_weight)
            next_state[name] = current + self.shared_step_size * update
        return next_state

    # ------------------------------------------------------------------- logs
    def summary_lines(self) -> List[str]:
        """Return a human-readable description of the parameter split."""
        lines = [f"==== {self.name} parameter split ===="]
        lines.append(
            f"total parameters: {self.total_numel:,} | CRAFT layer groups: {len(self.groups)}"
        )
        expert_tag = f"CRAFT step {self.expert_step_size:g}" if self.expert_use_craft else "FedAvg"
        lines.append(
            f"router groups: {len(self.router_group_ids)} ({self.router_numel:,} params, "
            f"CRAFT step {self.router_step_size:g}) | expert groups: "
            f"{len(self.expert_group_ids) if self.expert_use_craft else 0} "
            f"({self.expert_numel if self.expert_use_craft else 0:,} params, {expert_tag}) | "
            f"shared groups: {len(self.shared_group_ids)} "
            f"({self.total_numel - self.craft_numel:,} params, FedAvg step {self.shared_step_size:g})"
        )
        for group_id, group in enumerate(self.groups):
            if group_id in set(self.router_group_ids):
                tag = "CRAFT/R"
            elif group_id in set(self.expert_group_ids):
                tag = "CRAFT/E" if self.expert_use_craft else "FedAvg"
            else:
                tag = "FedAvg"
            lines.append(f"  [{tag:>7s}] {group['key']:<44s} {group['numel']:>10,d}")
        return lines


class RouterCRAFT(_RouterCRAFTBase):
    """Router CRAFT + expert FedAvg + everything else FedAvg (the fourth cell)."""

    name = "router_craft"
    expert_use_craft = False
    router_use_craft = True


class RouterExpertCRAFT(_RouterCRAFTBase):
    """Router CRAFT + expert CRAFT + everything else FedAvg."""

    name = "router_expert_craft"
    expert_use_craft = True
    router_use_craft = True
