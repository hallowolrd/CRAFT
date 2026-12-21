"""Expert-only CRAFT aggregation for the SwitchViT transfer experiment (B group).

Aggregation rule:

  * the 12 expert FFNs (blocks 2/4/6 x 4 experts, each contributing ``fc1`` and
    ``fc2`` weight/bias -> 24 CRAFT layer groups, 1,580,544 parameters at dim=128) are
    aggregated with the original CRAFT solver and server step 0.1;
  * every other tensor (router, attention, dense FFN, LayerNorm, patch
    embedding, CLS token, position embedding, classifier) is aggregated with
    sample-count weighted FedAvg and server step 1.0.

Both parts are computed from the same round-start global model and the same
client uploads, then written back into the global model in a single pass.
The CRAFT layer grouping, the projection solver, the previous-update history
and the zero-update handling are provided by :class:`base.CRAFTBase`.
"""

from __future__ import annotations

import base

ALGORITHM_NAME = "expert_craft"


class ExpertCRAFT(base.ExpertAggregator):
    def aggregate_expert(self, ctx):
        return self._solve_layer_group_update(
            ctx.client_updates, ctx.weights, ctx.previous_update, ctx.normalize_weights
        )


def build_aggregator(cfg, model):
    return ExpertCRAFT(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
