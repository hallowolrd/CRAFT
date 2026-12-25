"""FedVLA-EDA (ICCV 2025, Sec. 3.3, Eqs. 7-9), expert-only adaptation.

Use the existing Switch dispatch counts. The original EDA weights a trunk
layer; here only its expert tensors use those weights. Sampling, local
routing, shared FedAvg and both server step sizes stay with the framework.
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


class ExpertFedVLAEDA(base.ExpertAggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        self._layer_weights = {}
        super().__init__(cfg, model)

    def weight_mode(self, cfg):
        # EDA uses raw dispatch counts instead of the framework's rho weights.
        return "sample_count"

    def summary_lines(self):
        return super().summary_lines() + [
            "FedVLA-EDA: per-layer cosine weights from dispatch counts, experts only"
        ]

    def aggregate(self, server, res_clients):
        try:
            super().aggregate(server, res_clients)
        finally:
            self._layer_weights.clear()

    def aggregate_expert(self, ctx):
        if ctx.token_counts is None:
            raise ValueError("FedVLA-EDA requires expert_token_counts")
        block = ctx.block_id
        if block not in self._layer_weights:
            rows = [ctx.token_counts[cid][block] for cid in ctx.client_ids]
            self._layer_weights[block] = layer_weights(rows).to(ctx.client_updates)

        # Share one weight vector across all experts, FCs and biases in the
        # layer. Do not re-normalize over users of an individual expert.
        return self._layer_weights[block] @ ctx.client_updates


def build_aggregator(cfg, model):
    return ExpertFedVLAEDA(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
