"""SOMFed C1: centralized functional-neighbor adaptation, without MASS or P2P.

Use fixed Gaussian probes to compare changes to each same-ID expert in eval
mode. Average raw updates within neighborhoods, then by active sample share.
"""

import logging
import os

import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_somfed"
PROBE_COUNT = 64
NEIGHBORS = 5


def functional_changes(expert, prefix, states, probes):
    """Evaluate global and local FFNs together, without dropout or mode changes."""
    def linear(inputs, layer):
        key = f"{prefix}.{layer}"
        weights = torch.stack([s[key + ".weight"].to(probes) for s in states])
        result = torch.bmm(inputs, weights.transpose(1, 2))
        if key + ".bias" in states[0]:
            biases = torch.stack([s[key + ".bias"].to(probes) for s in states])
            result.add_(biases[:, None, :])
        return result

    hidden = linear(probes.expand(len(states), -1, -1), "fc1")
    if isinstance(expert, base.SwitchFFN):
        hidden = F.relu(hidden)
    elif isinstance(expert, base.DenseFFN):
        hidden = expert.act(hidden)
    else:
        raise TypeError(f"Unsupported SOMFed expert: {type(expert).__name__}")
    outputs = linear(hidden, "fc2")
    return (outputs[1:] - outputs[:1]).flatten(1)


def neighborhood(changes, dispatched):
    """Each effective client keeps itself and up to five positive peers."""
    norms = changes.norm(dim=1)
    valid = dispatched & (norms > 0)
    directions = F.normalize(changes, dim=1)
    scores = directions @ directions.T
    scores.masked_fill_(~(valid[:, None] & valid[None, :]), 0)
    scores.fill_diagonal_(0)
    # Break ties consistently in selected-client order.
    indices = scores.argsort(dim=1, descending=True, stable=True)[:, :NEIGHBORS]
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, indices, scores.gather(1, indices) > 0)
    mask.diagonal().copy_(valid)
    return mask


class ExpertSOMFed(base.ExpertAggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        keys = sorted({
            base.parse_expert_group_key(self.groups[i]["key"])
            for i in self.expert_group_ids
        })
        self._probes = {}
        for block, expert_id in keys:
            if block not in self._probes:
                expert = model.blocks[block].ffn.experts[expert_id]
                generator = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + block)
                self._probes[block] = torch.randn(
                    PROBE_COUNT, expert.fc1.in_features, generator=generator,
                    device="cpu", dtype=torch.float32,
                )
        self._neighbors = {}

    def summary_lines(self):
        return super().summary_lines() + [
            f"SOMFed C1: {PROBE_COUNT} fixed probes, positive top-{NEIGHBORS} "
            "functional neighbors plus self, active sample-weighted reduction"
        ]

    def weight_mode(self, cfg):
        return "sample_count"

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        states = [server.state] + [res_clients["models"][i] for i in ids]
        counts = res_clients["expert_token_counts"]
        device = next(server.model.parameters()).device
        try:
            for block, inputs in self._probes.items():
                probes = inputs.to(device)
                active = torch.as_tensor([counts[i][block] for i in ids], device=device) > 0
                for expert_id, expert in enumerate(server.model.blocks[block].ffn.experts):
                    prefix = f"blocks.{block}.ffn.experts.{expert_id}"
                    changes = functional_changes(expert, prefix, states, probes)
                    self._neighbors[block, expert_id] = neighborhood(
                        changes, active[:, expert_id]
                    )

            super().aggregate(server, res_clients)

            folder = getattr(self.cfg, "dir_res", None)
            if folder and len(ids) > 1:
                masks = torch.stack(list(self._neighbors.values()))
                total = len(masks) * len(ids) * (len(ids) - 1)
                rejected = int((~masks).sum() - (~masks.diagonal(dim1=1, dim2=2)).sum())
                logging.getLogger(os.path.join(folder, "train.log")).info(
                    "[SOMFed] round %d | excluded non-self pairs: %d/%d (%.2f%%)",
                    self.round_id - 1, rejected, total, 100 * rejected / total,
                )
        finally:
            self._neighbors.clear()

    def aggregate_expert(self, ctx):
        mask = self._neighbors[ctx.block_id, ctx.expert_id].to(ctx.weights)
        degree = mask.sum(dim=1)
        shares = ctx.weights * (degree > 0)
        total = shares.sum()
        # An entirely idle expert gets zero weights and stays unchanged.
        shares = shares / torch.where(total > 0, total, torch.ones_like(total))
        weights = (shares / degree.clamp_min(1)) @ mask
        return weights.to(ctx.client_updates) @ ctx.client_updates


def build_aggregator(cfg, model):
    return ExpertSOMFed(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
