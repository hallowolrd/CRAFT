"""Sample-count weighted FedAvg baseline with optional separate shared step.

所有公共实验流程由 base.py 负责；本文件只包含等权/样本量加权聚合策略及入口。
"""

from __future__ import annotations

import base

ALGORITHM_NAME = "fedavg"


class FedAvg(base.Aggregator):
    """Sample-count weighted local-update averaging with the configured server step."""

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.expert_step_size = float(cfg.server_lr)
        self.shared_step_size = base.shared_step(cfg, legacy_single_step=True)

    def aggregate(self, server, res_clients: dict) -> None:
        """Apply the sample-weighted local update with the configured server step."""
        selected = res_clients["selected_clients"]
        next_state = base.sample_weighted_fedavg_state(
            current_state=server.state,
            client_state_by_id=res_clients["models"],
            selected_client_ids=selected,
            client_weights=server.cfg.sample_weights,
            step=self.shared_step_size,
            expert_step=self.expert_step_size,
        )
        base.apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return FedAvg(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
