"""FedVLA (ICCV 2025, Eqs. 3-9) on the common Switch trunk.

EDA applies to sparse FFNs and their gates. The other shared parameters
including stem and head use the common sample-weighted FedAvg rule.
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


class DualGateFFN(base.MoEFFN):
    """Pass raw token scores between successive sparse blocks in one model."""

    def __init__(self, layer, scores, first, last):
        d, n = layer.router.in_features, layer.num_experts
        # Retain the initialized bank and the base layer's diagnostic fields.
        with torch.device("meta"):
            super().__init__(d, layer.experts[0].fc1.out_features, n, 1,
                             switch_dropout=0.0 if layer.switch else None)
        self.experts = layer.experts
        self.router = layer.router
        self.scores, self.last = scores, last
        weight = self.router.weight
        self.residual = None if first else torch.nn.Parameter(torch.eye(n, device=weight.device))
        # Initialize the decision threshold to the uniform probability.
        self.acceptance = torch.nn.Parameter(weight.new_full((n,), 2.0 / n))

    def forward(self, x, *, aux=None):
        logits = self.router(x.float())
        if self.residual is not None:
            logits = logits + F.linear(self.scores.pop(), self.residual)
        if not self.last:
            self.scores[:] = [logits]
        prob = logits.softmax(-1)
        margin = prob - 0.5 * self.acceptance
        active = margin > 0
        # Hard cutoff, no renormalization or forced minimum k. Use a
        # sigmoid straight-through derivative for the discrete decision.
        smooth = margin.sigmoid()
        gated = prob * (active.to(prob) + (smooth - smooth.detach()))
        if aux is not None:
            hits = active.float().sum((0, 1))
            aux.append(self.num_experts * (hits * prob.mean((0, 1))).sum() / hits.sum().clamp_min(1))
        out = torch.zeros_like(x)
        dispatched = 0
        for j, expert in enumerate(self.experts):
            rows, cols = active[..., j].nonzero(as_tuple=True)
            if not len(rows):
                continue
            values = expert(x[rows, cols]) * gated[rows, cols, j, None]
            out.index_put_((rows, cols), values.to(x), accumulate=True)
            dispatched += len(rows)
            if self.collect_dispatch_counts:
                self.expert_dispatch_counts[j] += len(rows)
        self.last_token_count = x.shape[0] * x.shape[1]
        self.last_dispatch_count = dispatched
        return out


class ExpertFedVLAEDA(base.Aggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.shared_step_size = base.shared_step(cfg)
        self.expert_step_size = float(cfg.server_lr)
        cfg.fedvla_threshold_scale = 0.5
        self.sparse = {}
        scores = []  # deepcopy preserves sharing within, never across, clients
        indices = [i for i, block in enumerate(model.blocks) if isinstance(block.ffn, base.MoEFFN)]
        for i in indices:
            block = model.blocks[i]
            block.ffn = DualGateFFN(block.ffn, scores, i == indices[0], i == indices[-1])
            self.sparse[i] = [f"blocks.{i}.ffn.{key}" for key in block.ffn.state_dict()]

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids, models = res_clients["selected_clients"], res_clients["models"]
        current = server.model.state_dict()
        state = base.sample_weighted_fedavg_state(
            current, models, ids, self.cfg.sample_weights, self.shared_step_size,
            skip_names={key for names in self.sparse.values() for key in names})
        for block, names in self.sparse.items():
            counts = [res_clients["expert_token_counts"][cid][block] for cid in ids]
            weights = layer_weights(counts).tolist()
            # Eq. 9 gives one weight per client and layer, including idle slots.
            for name in names:
                old = current[name]
                update = torch.zeros_like(old)
                for cid, weight in zip(ids, weights):
                    update.add_(models[cid][name] - old, alpha=weight)
                state[name] = old + self.expert_step_size * update
        base.apply_model_state(server.model, state)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return ExpertFedVLAEDA(cfg, model)


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, build_aggregator)
    server.state = server.model.state_dict()
    clients = base.Clients(cfg, dataset)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
