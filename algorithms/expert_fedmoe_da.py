"""FedMoE-DA (MSN 2024), centralized expert-only adaptation of Eqs. (9)-(11).

Every round, mix local experts within each block using local router rows as
proxies. Collapse the personalized copies of each expert by sample count for
the single global model. Shared tensors (including routers) use base FedAvg.
No personalized checkpoints, P2P exchange or stale routing matrix.
"""

import math

import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_fedmoe_da"


def mixing_matrix(proxies, neighbors, temperature):
    """Rows and columns are ordered by selected client, then expert index."""
    directions = F.normalize(proxies.float(), dim=1)
    scores = (directions @ directions.T).clamp_(-1, 1)
    # Include self even for a zero router row. Eq. (9) retains cutoff ties.
    scores.fill_diagonal_(1.0)
    if neighbors == 0:
        return torch.eye(len(scores), device=scores.device, dtype=scores.dtype)
    k = min(neighbors + 1, len(scores))
    cutoff = scores.topk(k, dim=1).values[:, -1:]
    scores.masked_fill_(scores < cutoff, -torch.inf)
    return torch.softmax((scores - 1.0) / temperature, dim=1)


class ExpertFedMoEDA(base.ExpertAggregator):
    def __init__(self, cfg, model):
        self.neighbors = int(getattr(cfg, "fedmoe_da_neighbors", 5))
        self.temperature = float(getattr(cfg, "fedmoe_da_temperature", 1.0))
        if self.neighbors < 0 or not (0 < self.temperature < math.inf):
            raise ValueError("FedMoE-DA requires P >= 0 and finite temperature > 0")
        self._matrices = {}
        super().__init__(cfg, model)

    def summary_lines(self):
        return super().summary_lines() + [
            f"FedMoE-DA global adaptation: P={self.neighbors}, "
            f"temperature={self.temperature:g}, refresh every round"
        ]

    def weight_mode(self, cfg):
        return "sample_count"

    def aggregate(self, server, res_clients):
        try:
            super().aggregate(server, res_clients)
        finally:
            self._matrices.clear()

    def _stack_group_updates(self, group, client_state_by_id, current_state,
                             selected_client_ids, device):
        """Build global-target minus personalized-local rows, one FC at a time."""
        block, target = base.parse_expert_group_key(group["key"])
        prefix = f"blocks.{block}.ffn"
        router = f"{prefix}.router.weight"
        count = current_state[router].size(0)
        states = [client_state_by_id[i] for i in selected_client_ids]
        if block not in self._matrices:
            proxies = torch.cat([state[router].to(device) for state in states])
            self._matrices[block] = mixing_matrix(
                proxies, self.neighbors, self.temperature
            )

        # Each row mixes one client's target expert with same-layer sources.
        weights = self._matrices[block][target::count]
        names = [name for name, _, _ in group["specs"]]
        reference = torch.cat([current_state[n].to(device).flatten() for n in names])
        mixed = reference.new_zeros((len(states), reference.numel()))
        for source in range(count):
            source_names = [
                n.replace(f".experts.{target}.", f".experts.{source}.") for n in names
            ]
            # Mix parameters, not deltas from different expert initializations.
            rows = torch.stack([
                torch.cat([state[n].to(device).flatten() for n in source_names])
                for state in states
            ])
            mixed.addmm_(weights[:, source::count].to(rows.dtype), rows)
            del rows
        return reference - mixed

    def aggregate_expert(self, ctx):
        return ctx.weights @ ctx.client_updates


def build_aggregator(cfg, model):
    return ExpertFedMoEDA(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
