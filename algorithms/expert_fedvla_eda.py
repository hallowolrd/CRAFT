"""FedVLA-EDA (ICCV 2025, Sec. 3.3, Eqs. 7-9), expert-only adaptation.

Variant C multiplies each client's original EDA layer weight by its local
dispatch fraction for each expert, then normalizes across clients. Sampling,
local routing, shared FedAvg and both server step sizes stay unchanged.
"""

import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_fedvla_eda"


def layer_weights(counts):
    """Client weights from a [participating clients, experts] count matrix."""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    if counts.ndim != 2 or not counts.numel():
        raise ValueError("EDA requires a nonempty client-by-expert matrix")
    if not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("EDA requires finite, nonnegative dispatch counts")

    # Include self-similarity. A client with no dispatch has a zero row.
    directions = F.normalize(counts, dim=1)
    scores = (directions @ directions.T).sum(dim=1)
    total = scores.sum()
    if total == 0:
        return torch.zeros_like(scores)  # no signal: keep this layer unchanged
    return scores / total


def expert_weights(counts):
    """Return [client, expert] weights, with zero columns for idle experts."""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    eda = layer_weights(counts)
    # A client with no dispatch has zero share for every expert.
    fractions = counts / counts.sum(dim=1, keepdim=True).clamp_min(1)
    scores = eda[:, None] * fractions
    totals = scores.sum(dim=0, keepdim=True)
    return scores / totals.masked_fill(totals == 0, 1)


class ExpertFedVLAEDA(base.ExpertAggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        self._expert_weights = {}
        super().__init__(cfg, model)

    def weight_mode(self, cfg):
        # EDA uses raw dispatch counts instead of the framework's rho weights.
        return "sample_count"

    def summary_lines(self):
        return super().summary_lines() + [
            "FedVLA-EDA C: layer cosine weights times per-client expert dispatch fractions"
        ]

    def aggregate(self, server, res_clients):
        try:
            super().aggregate(server, res_clients)
        finally:
            self._expert_weights.clear()

    def aggregate_expert(self, ctx):
        if ctx.token_counts is None:
            raise ValueError("FedVLA-EDA requires expert_token_counts")
        block = ctx.block_id
        if block not in self._expert_weights:
            rows = [ctx.token_counts[cid][block] for cid in ctx.client_ids]
            self._expert_weights[block] = expert_weights(rows).to(ctx.client_updates)

        # Both FC groups of an expert use the same client weights.
        weights = self._expert_weights[block][:, ctx.expert_id]
        return weights @ ctx.client_updates


def build_aggregator(cfg, model):
    return ExpertFedVLAEDA(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
