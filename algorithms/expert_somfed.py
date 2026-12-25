"""Centralized, expert-only SOMFed adaptation (FGCS 2025).

Compare complete local expert parameters for the same block and expert ID.
Simulate one synchronous neighbor exchange by averaging each neighborhood
uniformly, then reduce the resulting copies by client sample share. This
global reduction replaces persistent peer models. No MASS or P2P transport.
"""

import logging
import os

import torch

import base


ALGORITHM_NAME = "expert_somfed"
THRESHOLD = 0.6


def neighborhood(gram):
    """Return the inclusive cosine mask. Zero vectors only retain themselves."""
    norms = gram.diagonal().sqrt()
    products = norms[:, None] * norms[None, :]
    keep = (products > 0) & (gram >= THRESHOLD * products)
    return keep.fill_diagonal_(True)


class ExpertSOMFed(base.ExpertAggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self._names = {}
        for group_id in self.expert_group_ids:
            group = self.groups[group_id]
            key = base.parse_expert_group_key(group["key"])
            self._names.setdefault(key, []).extend(group["names"])
        self._neighbors = {}

    def summary_lines(self):
        return super().summary_lines() + [
            f"SOMFed: whole-expert parameter cosine >= {THRESHOLD}, "
            "uniform neighbor mean followed by sample-weighted global mean"
        ]

    def weight_mode(self, cfg):
        return "sample_count"

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        states = [res_clients["models"][i] for i in ids]
        device = next(server.model.parameters()).device
        try:
            for key, names in self._names.items():
                # Summing Gram matrices equals concatenating FC1, FC2 and
                # biases, without materializing all expert vectors at once.
                gram = torch.zeros((len(ids), len(ids)), device=device)
                for name in names:
                    rows = torch.stack([state[name].flatten() for state in states])
                    rows = rows.to(device=device, dtype=gram.dtype)
                    gram.addmm_(rows, rows.T)
                    del rows
                self._neighbors[key] = neighborhood(gram)

            super().aggregate(server, res_clients)

            folder = getattr(self.cfg, "dir_res", None)
            if folder and len(ids) > 1:
                masks = torch.stack(list(self._neighbors.values()))
                total = len(masks) * len(ids) * (len(ids) - 1)
                rejected = int((~masks).sum())
                logging.getLogger(os.path.join(folder, "train.log")).info(
                    "[SOMFed] round %d | excluded non-self pairs: %d/%d (%.2f%%)",
                    self.round_id - 1, rejected, total, 100 * rejected / total,
                )
        finally:
            self._neighbors.clear()

    def aggregate_expert(self, ctx):
        mask = self._neighbors[ctx.block_id, ctx.expert_id].to(ctx.client_updates)
        # Combine both linear averages before applying them to the deltas.
        # All local copies of this expert started at the same global value.
        weights = (ctx.weights / mask.sum(dim=1)) @ mask
        return weights @ ctx.client_updates


def build_aggregator(cfg, model):
    return ExpertSOMFed(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
