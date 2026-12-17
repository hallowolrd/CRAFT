"""Server-side CRAFT aggregation: the full-model conflict-resolved projection.

所有公共实验流程、参数分组与投影求解器由 base.py 提供；本文件只包含 CRAFT
算法在全部 layer group 上求解并写回全局模型的策略及入口。
"""

from __future__ import annotations

import base
import torch

ALGORITHM_NAME = "craft"


class CRAFT(base.CRAFTBase):
    """CRAFT aggregation with layerwise conflict mitigation."""

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.expert_rho_mode = base.resolve_expert_rho_mode(cfg)

    def aggregate(self, server, res_clients: dict) -> None:
        """Aggregate selected client states and update the server model."""
        selected_client_ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        current_state = server.state
        client_state_by_id = res_clients["models"]
        device = next(server.model.parameters()).device

        client_update_matrix = self._stack_client_updates(
            client_state_by_id=client_state_by_id,
            current_state=current_state,
            selected_client_ids=selected_client_ids,
            device=device,
        )
        if self.expert_rho_mode == "uniform":
            selected_client_weights = self._make_uniform_client_weights(
                selected_client_ids,
                like=client_update_matrix,
            )
            normalize_weights = True
        elif self.expert_rho_mode == "uniform_unnorm":
            selected_client_weights = self._make_global_uniform_client_weights(
                selected_client_ids,
                server.cfg.m,
                like=client_update_matrix,
            )
            normalize_weights = False
        elif self.expert_rho_mode == "sample_count_unnorm":
            selected_client_weights = self._make_selected_client_weights(
                all_client_weights=server.cfg.sample_weights,
                selected_client_ids=selected_client_ids,
                like=client_update_matrix,
                normalize=False,
            )
            normalize_weights = False
        else:
            selected_client_weights = self._make_selected_client_weights(
                all_client_weights=server.cfg.sample_weights,
                selected_client_ids=selected_client_ids,
                like=client_update_matrix,
            )
            normalize_weights = True

        aggregate_update = self._compute_layerwise_craft_update(
            client_update_matrix=client_update_matrix,
            selected_client_weights=selected_client_weights,
            normalize_weights=normalize_weights,
        )
        next_state = self._apply_server_update(current_state, aggregate_update)

        base.apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return CRAFT(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
