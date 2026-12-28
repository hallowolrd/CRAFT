"""Fed-MoE (IJCAI 2025), B1 adaptation for a single global Switch model.

Reserve 1% of training examples. Probe complete local classifiers and the
pre-round global routers on the same examples. For each expert, average
confidence over examples using its gate probabilities, then apply softmax
over clients that dispatched tokens to it during this round.
No separate main expert or server gate training: shared tensors use FedAvg.
"""

import copy

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

import base


ALGORITHM_NAME = "expert_fed_moe"


def reserve_reference(cfg, dataset):
    """Remove a reproducible proportional stratified holdout from client IDs."""
    train = dataset["train"]
    labels = np.asarray(train.labels)
    rng = np.random.default_rng(cfg.seed)
    classes, counts = np.unique(labels, return_counts=True)
    size = max(1, round(len(labels) * 0.01))
    quotas = counts * size / len(labels)
    take = np.floor(quotas).astype(int)
    take[np.argsort(take - quotas)[:size - take.sum()]] += 1
    indices = np.concatenate([
        rng.choice(np.flatnonzero(labels == label), int(n), replace=False)
        for label, n in zip(classes, take, strict=True)
    ])
    rng.shuffle(indices)
    keep = np.ones(len(labels), dtype=bool)
    keep[indices] = False
    # Preserve the original assignment of remaining examples where possible.
    split = {i: ids[keep[ids]] for i, ids in dataset["split_dict"]["train"].items()}
    if min(map(len, split.values())) < cfg.min_samples:
        split = base._enforce_min_total_samples_per_client(split, cfg.min_samples, rng)
    dataset["split_dict"]["train"] = split
    cfg.data_train = sum(map(len, split.values()))
    cfg.sample_weights = base.cal_sample_weights(cfg, dataset)
    cfg.fed_moe_reference_size = len(indices)
    cfg.fed_moe_reference_indices = indices.tolist()

    # Use deterministic image preprocessing on training images only.
    text = cfg.dataset in base.TEXT_LENGTHS
    if not text:
        parts = train.datasets if isinstance(train, ConcatDataset) else [train]
        views = [copy.copy(part) for part in parts]
        for view in views:
            view.transform = dataset["server_test"].transform
        train = ConcatDataset(views)
    loader = DataLoader(
        Subset(train, indices.tolist()), batch_size=cfg.server_eval_bs,
        generator=torch.Generator().manual_seed(cfg.seed),
        collate_fn=base._pad_text if text else None,
    )
    return list(loader)


def sample_routes(logits, inputs):
    """Average pre-top-k probabilities per image, sequence or whole question."""
    probs = logits.float().softmax(-1)
    if inputs.ndim == 4:
        return probs.mean(dim=1)
    # SwitchSmall8 packs non-padding tokens in input order across all options.
    lengths = inputs.ne(0).flatten(1).sum(1)
    return torch.segment_reduce(probs.squeeze(0), "mean", lengths=lengths)


def conditional_weights(gate, confidence, counts):
    """Return [expert, client] weights. Dispatch counts only determine eligibility."""
    scores = (gate.T @ confidence) / gate.sum(dim=0)[:, None].clamp_min(1e-12)
    active = torch.as_tensor(counts, device=scores.device).T > 0
    # Avoid softmax over all -inf for idle experts, then zero their entire row.
    logits = scores.masked_fill(~active, -torch.inf)
    logits = logits.masked_fill(~active.any(dim=1, keepdim=True), 0.0)
    return logits.softmax(dim=1).masked_fill(~active, 0.0)


@torch.no_grad()
def probe_weights(model, states, batches, client_counts):
    """Return block -> [expert, selected client] correlations for this round."""
    probe = copy.deepcopy(model).eval()
    device = next(probe.parameters()).device
    batches = [base.move_batch_to_device(batch, device) for batch in batches]
    routes = {}
    handles = []
    for i, block in enumerate(probe.blocks):
        if isinstance(block.ffn, base.MoEFFN):
            routes[i] = []
            def capture(module, args, logits, layer=i):
                routes[layer].append(sample_routes(logits, inputs))
            handles.append(block.ffn.router.register_forward_hook(capture))
    try:
        for inputs, _ in batches:
            probe(inputs)
    finally:
        for handle in handles:
            handle.remove()

    columns = []
    for state in states:
        probe.load_state_dict(state)
        columns.append(torch.cat([
            probe(x).float().softmax(-1).gather(1, y[:, None]) for x, y in batches
        ]))
    confidence = torch.cat(columns, dim=1)
    weights = {}
    for layer, pieces in routes.items():
        gate = torch.cat(pieces)
        counts = [client[layer] for client in client_counts]
        weights[layer] = conditional_weights(gate, confidence, counts)
        if not torch.isfinite(weights[layer]).all():
            raise FloatingPointError(f"Invalid Fed-MoE weights in block {layer}")
    return weights


class ExpertFedMoE(base.ExpertAggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model, reference):
        self.reference = reference
        self._weights = {}
        super().__init__(cfg, model)

    def summary_lines(self):
        return super().summary_lines() + [
            f"Fed-MoE B1: {self.cfg.fed_moe_reference_size} held-out training samples, "
            "gate-weighted confidence, softmax over active clients only"
        ]

    def weight_mode(self, cfg):
        return "sample_count"

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        states = (res_clients["models"][i] for i in ids)
        counts = [res_clients["expert_token_counts"][i] for i in ids]
        self._weights = probe_weights(server.model, states, self.reference, counts)
        try:
            super().aggregate(server, res_clients)
        finally:
            self._weights.clear()

    def aggregate_expert(self, ctx):
        weights = self._weights[ctx.block_id][ctx.expert_id]
        return weights.to(ctx.client_updates) @ ctx.client_updates


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    reference = reserve_reference(cfg, dataset)
    server = base.Server(cfg, lambda config, model: ExpertFedMoE(config, model, reference))
    clients = base.Clients(cfg, dataset)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
