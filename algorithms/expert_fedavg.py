"""Sample-weighted FedAvg through the per-expert aggregation interface.

Use the same CLI and step settings as fedavg.py. For full-step FedAvg pass
--server_lr 1.0 --shared_server_lr 1.0 to both entries.
"""

import torch

import base

ALGORITHM_NAME = "expert_fedavg"


class ExpertFedAvg(base.ExpertAggregator):
    """Average every expert over the same clients as the shared tensors."""

    # Match FedAvg's original single step and its optional unified policy.
    legacy_single_step = True

    def weight_mode(self, cfg):
        # CRAFT-specific rho options do not change sample-weighted FedAvg.
        return "sample_count"

    def aggregate_expert(self, ctx):
        # Match sample_weighted_fedavg_state's Python-float normalization and
        # accumulation order. ctx.weights has already been cast to model dtype.
        weights = [float(self.cfg.sample_weights[i]) for i in ctx.client_ids]
        total = sum(weights)
        if total <= 0:
            raise ValueError("FedAvg requires at least one training sample.")

        # The framework subtracts global-minus-local updates. Zero rows still
        # contribute their sample mass to the denominator, even for idle experts.
        update = torch.zeros_like(ctx.client_updates[0])
        for row, weight in zip(ctx.client_updates, weights, strict=True):
            update.add_(row, alpha=weight / total)
        return update


def build_aggregator(cfg, model):
    return ExpertFedAvg(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
