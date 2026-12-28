"""FedMoE-DA adapted to a single global Switch model (A2).

Query active local experts with the post-FedAvg global router. The retained
experts are mixed directly, without a second sample-weighted reduction.
This is a centralized adaptation, not personalized P2P training.
"""

import math

import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_fedmoe_da"


def mixing_matrix(global_router, proxies, active, neighbors, temperature):
    """Global targets x local sources, ordered by client then expert."""
    targets = F.normalize(global_router.float(), dim=1)
    sources = F.normalize(proxies.float(), dim=1)
    scores = (targets @ sources.T).clamp_(-1, 1)
    if neighbors == 0:
        return torch.zeros_like(scores)

    # There is no self entry for a global query. Keep ties at the P-th
    # active score, or all active sources when fewer than P are available.
    scores.masked_fill_(~active.flatten(), -torch.inf)
    k = min(neighbors, scores.size(1))
    cutoff = scores.topk(k, dim=1).values[:, -1:]
    scores.masked_fill_(scores < cutoff, -torch.inf)
    # Avoid softmax(-inf, ..., -inf) for an entirely idle layer.
    valid = torch.isfinite(scores.amax(dim=1, keepdim=True))
    logits = (scores - 1.0).masked_fill(~valid, 0.0) / temperature
    return torch.softmax(logits, dim=1).masked_fill(~valid, 0.0)


class ExpertFedMoEDA(base.ExpertAggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        self.neighbors = int(getattr(cfg, "fedmoe_da_neighbors", 5))
        self.temperature = float(getattr(cfg, "fedmoe_da_temperature", 1.0))
        if self.neighbors < 0 or not (0 < self.temperature < math.inf):
            raise ValueError("FedMoE-DA requires P >= 0 and finite temperature > 0")
        self._matches = {}
        self._shared = None
        self._counts = None
        super().__init__(cfg, model)

    def summary_lines(self):
        return super().summary_lines() + [
            f"FedMoE-DA A2: post-FedAvg router, active sources only, "
            f"P={self.neighbors}, temperature={self.temperature:g}"
        ]

    def weight_mode(self, cfg):
        return "sample_count"

    def aggregate(self, server, res_clients):
        try:
            self._counts = res_clients["expert_token_counts"]
            super().aggregate(server, res_clients)
        finally:
            self._matches.clear()
            self._shared = self._counts = None

    def _shared_fedavg_state(self, **kwargs):
        # Reuse exactly the router that base will install for the next round.
        self._shared = super()._shared_fedavg_state(**kwargs)
        return self._shared

    def _block_matches(self, block, states, ids, device):
        router = f"blocks.{block}.ffn.router.weight"
        target = self._shared[router].to(device)
        proxies = torch.cat([state[router].to(device) for state in states])
        active = torch.as_tensor(
            [self._counts[cid][block] for cid in ids], device=device
        ) > 0
        weights = mixing_matrix(
            target, proxies, active, self.neighbors, self.temperature
        ).view(target.size(0), len(ids), target.size(0))
        # Transfer indices once per block, reusing the same sources for both FCs.
        matches = [[] for _ in range(target.size(0))]
        for e, client, source in weights.nonzero().tolist():
            matches[e].append((client, source, weights[e, client, source]))
        return matches

    def _stack_group_updates(self, group, client_state_by_id, current_state,
                             selected_client_ids, device):
        """One preweighted contribution per client to the global target."""
        block, target = base.parse_expert_group_key(group["key"])
        states = [client_state_by_id[i] for i in selected_client_ids]
        if block not in self._matches:
            self._matches[block] = self._block_matches(
                block, states, selected_client_ids, device
            )
        names = group["names"]
        reference = torch.cat([current_state[n].to(device).flatten() for n in names])
        updates = reference.new_zeros((len(states), reference.numel()))
        for client, source, weight in self._matches[block][target]:
            source_names = [
                n.replace(f".experts.{target}.", f".experts.{source}.") for n in names
            ]
            local = torch.cat([states[client][n].to(device).flatten() for n in source_names])
            # Always subtract from the target, even for a different source ID.
            updates[client].add_((reference - local) * weight)
        return updates

    def aggregate_expert(self, ctx):
        # Base applies the expert step once. No matches means a zero update.
        return ctx.client_updates.sum(dim=0)


def build_aggregator(cfg, model):
    return ExpertFedMoEDA(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
