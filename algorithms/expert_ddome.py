"""DDOME (NeurIPS 2025) adapted to the shared Switch backbone.

Use one diverse anchor per expert index across blocks. Normal clients rank
experts per layer on their local data before training. Existing routers serve
as rankers instead of a separate common encoder/MLP. Keep global evaluation,
the shared FedAvg step and the project's expert server step. Full state dicts
are still transmitted in this simulator; no communication savings are claimed.
"""

from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_ddome"


def choose_anchors(cfg, dataset):
    """Cover dominant classes, then maximize reliability-weighted diversity."""
    if cfg.m < cfg.num_experts:
        raise ValueError("DDOME needs at least one client per expert index")
    labels = np.asarray(dataset["train"].labels, dtype=np.int64)
    splits = dataset["split_dict"]["train"]
    hist = np.stack([np.bincount(labels[splits[i]], minlength=cfg.num_classes)
                     for i in range(cfg.m)])
    # Seeded ordering breaks ties without consuming the training RNG.
    order = np.random.default_rng(cfg.seed).permutation(cfg.m)
    hist = hist[order]
    sizes = hist.sum(axis=1)
    available = sizes > 0
    if available.sum() < cfg.num_experts:
        raise ValueError("DDOME needs one nonempty client per expert")
    profiles = hist / sizes.clip(min=1)[:, None]
    reliability = sizes / (sizes + cfg.bs)
    distances = np.ones(cfg.m)
    selected = []

    def select(i):
        selected.append(int(order[i]))
        available[i] = False
        delta = np.linalg.norm(profiles - profiles[i], axis=1)
        if len(selected) == 1:
            distances[:] = delta
        else:
            np.minimum(distances, delta, out=distances)

    if cfg.num_classes <= cfg.num_experts:
        dominant = hist.argmax(axis=1)
        # Reserve dominant representatives before filling classes with none.
        for label in np.unique(dominant[available]):
            candidates = available & (dominant == label)
            score = profiles[:, label] * reliability
            select(np.where(candidates, score, -np.inf).argmax())
        for label in np.setdiff1d(np.arange(cfg.num_classes), dominant[sizes > 0]):
            candidates = available & (hist[:, label] > 0)
            if candidates.any():
                score = profiles[:, label] * reliability
                select(np.where(candidates, score, -np.inf).argmax())

    # With more classes than experts, start from the most reliable client.
    while len(selected) < cfg.num_experts:
        score = reliability * distances
        if not score[available].any():
            score = reliability  # remaining profiles duplicate existing anchors
        select(np.where(available, score, -np.inf).argmax())
    return selected


class DDOMEServer(base.Server):
    def __init__(self, cfg, algorithm_builder):
        self.anchors = np.asarray(cfg.ddome_anchors, dtype=np.int64)
        self.normal = np.setdiff1d(np.arange(cfg.m), self.anchors)
        self.rng = np.random.default_rng(cfg.seed)
        super().__init__(cfg, algorithm_builder)

    def select_clients(self, frac):
        n = max(1, int(np.ceil(frac if frac > 1 else frac * self.cfg.m)))
        if n > self.cfg.m:
            raise ValueError("More selected clients than available clients")
        # Stochastic rounding also permits normal participation for n=1.
        quota = n * self.cfg.ddome_anchor_fraction
        k = min(len(self.anchors), max(n - len(self.normal), int(quota + self.rng.random())))
        active = np.concatenate([self.rng.choice(self.anchors, k, replace=False),
                                 self.rng.choice(self.normal, n - k, replace=False)])
        self.active_clients = self.rng.permutation(active)
        return self.active_clients


@torch.no_grad()
def rank_local(model, cfg, dataset):
    """Pair the best mean router response with a complementary expert."""
    scores = []
    handles = []

    def observe(router, args, logits, *, score):
        probs = logits.float().softmax(-1)
        if inputs.ndim == 4:
            means = probs.mean(1)
        else:
            # SwitchSmall8 packs valid tokens; count all options per question.
            lengths = inputs.ne(0).flatten(1).sum(1)
            means = torch.segment_reduce(probs.squeeze(0), "mean", lengths=lengths)
        score.append(means)

    model.eval()
    try:
        for layer in model.moe_layers():
            score = []
            scores.append(score)
            handles.append(layer.router.register_forward_hook(partial(observe, score=score)))
        for batch in base.init_data_loader(cfg, dataset, shuffle=False):
            inputs, _ = base.move_batch_to_device(batch, cfg.device)
            model(inputs)
    finally:
        for handle in handles:
            handle.remove()
        model.train()
    choices = []
    for batches in scores:
        responses = torch.cat(batches, dim=0)
        ranking = responses.mean(dim=0).topk(cfg.ddome_candidates).indices
        if cfg.ddome_candidates >= 2:
            # Reward improvements on individual examples over the first choice.
            best = responses.index_select(1, ranking[:1])
            gain = (responses - best).clamp_min_(0).sum(dim=0)
            gain.index_fill_(0, ranking[:1], -torch.inf)
            value, index = gain.max(dim=0)
            second = torch.where(value > 0, index, ranking[1])
            # Keep additional candidates distinct if a wider top-k is configured.
            tail = torch.where(ranking[2:] == second, ranking[1], ranking[2:])
            ranking = torch.cat((ranking[:1], second.view(1), tail))
        choices.append(ranking)
    return choices


class DDOMEClients(base.Clients):
    """Use base.Clients' policy hooks on local model copies only."""

    def __init__(self, cfg, dataset):
        super().__init__(cfg, dataset)
        self.anchor_map = {int(cid): e for e, cid in enumerate(cfg.ddome_anchors)}
        self.local_policy = self

    def local_update(self, model_server, selected_clients, round_t):
        self.pending = iter(map(int, selected_clients))
        return super().local_update(model_server, selected_clients, round_t)

    def prepare_round(self, model_server):
        pass

    def begin_client(self, model):
        self.cid = next(self.pending)
        self.anchor = self.anchor_map.get(self.cid)
        if self.anchor is None:
            choices = rank_local(model, self.cfg, base.DatasetSplit(self.datasets, self.cid))
        self.handles = []
        for i, layer in enumerate(model.moe_layers()):
            mask = torch.ones(layer.num_experts, dtype=torch.bool, device=self.device)
            if self.anchor is not None:
                layer.top_k = 1
                mask[self.anchor] = False
            else:
                mask[choices[i]] = False
            self.handles.append(layer.router.register_forward_hook(
                partial(self.restrict, mask=mask)))

    def begin_batch(self, data, labels):
        self.losses = []

    def restrict(self, router, args, logits, *, mask):
        if self.anchor is not None:
            # Independent ranker supervision: do not train the backbone or
            # earlier experts through the anchor classification objective.
            scores = F.linear(args[0].detach(), router.weight, router.bias)
            self.losses.append(-scores.float().log_softmax(-1)[..., self.anchor].mean())
        return logits.masked_fill(mask, -torch.inf)

    def penalty(self, model, model_server):
        return torch.stack(self.losses).mean() if self.losses else 0.0

    def finish_client(self, model, client_i, res_clients):
        for handle in self.handles:
            handle.remove()
        self.losses.clear()
        if self.cid != client_i:
            raise RuntimeError("DDOME client order mismatch")


class ExpertDDOME(base.ExpertAggregator):
    requires_activation_counts = True

    def weight_mode(self, cfg):
        return "sample_count"

    def aggregate_expert(self, ctx):
        # FedAvg restricted to clients that actually dispatched tokens here.
        # Counts are membership indicators, not extra weights.
        active = [j for j, cid in enumerate(ctx.client_ids)
                  if ctx.token_counts[cid][ctx.block_id][ctx.expert_id] > 0]
        if not active:
            return torch.zeros_like(ctx.client_updates[0])
        weights = ctx.weights[active]
        return (weights / weights.sum()) @ ctx.client_updates[active]


def build_aggregator(cfg, model):
    return ExpertDDOME(cfg, model)


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    cfg.ddome_anchors = choose_anchors(cfg, dataset)
    cfg.ddome_anchor_fraction = 0.30
    cfg.ddome_candidates = min(cfg.num_experts, max(2, cfg.top_k))
    server = DDOMEServer(cfg, build_aggregator)
    clients = DDOMEClients(cfg, dataset)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
