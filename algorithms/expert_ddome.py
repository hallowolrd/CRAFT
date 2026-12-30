"""DDOME (NeurIPS 2025, Algorithm 1) with layer-wise Switch experts.

Use detached, pooled Switch features in place of the paper's pretrained
common encoder. In global evaluation each example can choose any expert,
without fitting on test clients. All eight slots stay in the simulator.
Average ranker and expert copies by contributor. The separately trained
Switch backbone and global classifier retain sample weighting.
"""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import base


ALGORITHM_NAME = "expert_ddome"


def choose_anchors(cfg, dataset):
    """Appendix A: sample from the existing Dirichlet population."""
    splits = dataset["split_dict"]["train"]
    eligible = [i for i in range(cfg.m) if len(splits[i])]
    if len(eligible) < cfg.num_experts:
        raise ValueError("DDOME needs one nonempty client per expert")
    return np.random.default_rng(cfg.seed).choice(
        eligible, cfg.num_experts, replace=False).tolist()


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


def set_lengths(model, args):
    # SwitchSmall8 packs the valid tokens of all sequences into a single row.
    x = args[0]
    lengths = x.ne(0).flatten(1).sum(1) if x.ndim < 4 else None
    for layer in model.moe_layers():
        layer.lengths = lengths


class RankedFFN(base.MoEFFN):
    def __init__(self, layer):
        d, n = layer.router.in_features, layer.num_experts
        # Retain the initialized bank and the base layer's diagnostic fields.
        with torch.device("meta"):
            super().__init__(d, layer.experts[0].fc1.out_features, n, 1,
                             switch_dropout=0.0 if layer.switch else None)
        self.experts = layer.experts
        self.router = nn.Sequential(nn.Linear(d, d), nn.ReLU(), layer.router).to(layer.router.weight)
        self.anchor = self.candidates = self.lengths = self.rank_loss = self.total = None

    def forward(self, x, *, aux=None):
        if self.lengths is None:
            features = x.mean(1)
        else:
            features = torch.segment_reduce(x.squeeze(0), "mean", lengths=self.lengths)
        logits = self.router(features.detach())
        probs = logits.float().softmax(-1)
        if self.total is not None:
            self.total.add_(probs.sum(0))
        if aux is not None:
            aux.append(logits.new_zeros(()))
        self.last_token_count = x.size(0) * x.size(1)
        if self.anchor is not None:
            target = logits.new_full((len(logits),), self.anchor, dtype=torch.long)
            self.rank_loss = F.cross_entropy(logits, target)
            if self.collect_dispatch_counts:
                self.expert_dispatch_counts[self.anchor] += self.last_token_count
            self.last_dispatch_count = self.last_token_count
            return self.experts[self.anchor](x)

        if self.lengths is not None:
            probs = probs.repeat_interleave(self.lengths, dim=0, output_size=x.size(1)).unsqueeze(0)
        else:
            probs = probs.unsqueeze(1).expand(-1, x.size(1), -1)
        if self.candidates is not None:
            # Normal clients train both experts with the full ranker probabilities.
            self.last_dispatch_count = len(self.candidates) * self.last_token_count
            out = torch.zeros_like(x)
            for j in self.candidates:
                if self.collect_dispatch_counts:
                    self.expert_dispatch_counts[j] += self.last_token_count
                out = out + probs[..., j, None] * self.experts[j](x)
            return out

        # Hard top-1 classification at inference and during the ranking pass.
        winner = probs.argmax(-1)
        out = torch.zeros_like(x)
        for j, expert in enumerate(self.experts):
            mask = winner == j
            if mask.any():
                out[mask] = expert(x[mask])
        self.last_dispatch_count = self.last_token_count
        return out


@torch.no_grad()
def rank_local(model, cfg, dataset):
    """Sum example-level scores over the entire local training split."""
    layers = model.moe_layers()
    model.eval()
    try:
        for layer in layers:
            layer.total = torch.zeros(layer.num_experts, device=cfg.device)
        for batch in base.init_data_loader(cfg, dataset, shuffle=False):
            inputs, _ = base.move_batch_to_device(batch, cfg.device)
            model(inputs)
        for layer in layers:
            layer.candidates = layer.total.topk(cfg.ddome_candidates).indices.tolist()
    finally:
        for layer in layers:
            layer.total = None
        model.train()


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
        anchor = self.anchor_map.get(self.cid)
        if anchor is None:
            rank_local(model, self.cfg, base.DatasetSplit(self.datasets, self.cid))
        else:
            for layer in model.moe_layers():
                layer.anchor = anchor

    def begin_batch(self, data, labels):
        pass

    def penalty(self, model, model_server):
        losses = [layer.rank_loss for layer in model.moe_layers() if layer.rank_loss is not None]
        return torch.stack(losses).mean() if losses else 0.0

    def finish_client(self, model, client_i, res_clients):
        if self.cid != client_i:
            raise RuntimeError("DDOME client order mismatch")


class ExpertDDOME(base.ExpertAggregator):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        self.ranker_names = {k for k in model.state_dict() if ".ffn.router." in k}
        cfg.ddome_shared_rule = "uniform_ranker_sample_weighted_backbone_and_head"
        cfg.expert_rho_mode = "uniform"
        super().__init__(cfg, model)

    def weight_mode(self, cfg):
        return "uniform"

    def summary_lines(self):
        return [
            f"DDOME: {self.total_numel:,} parameters, {self.expert_numel:,} expert parameters",
            f"Experts: mean over dispatching clients only (step {self.expert_step_size:g})",
            f"Rankers: mean over participating clients (step {self.shared_step_size:g})",
            f"Backbone and classifier: sample-weighted FedAvg (step {self.shared_step_size:g})",
        ]

    def _shared_fedavg_state(self, current_state, client_state_by_id, selected_client_ids):
        # Algorithm 1: every participating client returns the ranker Wr.
        state = base.sample_weighted_fedavg_state(
            current_state, client_state_by_id, selected_client_ids, self.cfg.sample_weights,
            self.shared_step_size, skip_names=self.expert_names.union(self.ranker_names))
        rankers = {k: current_state[k] for k in self.ranker_names}
        state.update(base.sample_weighted_fedavg_state(
            rankers, client_state_by_id, selected_client_ids, [1.0] * self.cfg.m,
            self.shared_step_size))
        return state

    def aggregate_expert(self, ctx):
        # Each copy of Wi gets one vote, regardless of sample or token count.
        active = [j for j, cid in enumerate(ctx.client_ids)
                  if ctx.token_counts[cid][ctx.block_id][ctx.expert_id] > 0]
        if not active:
            return torch.zeros_like(ctx.client_updates[0])
        return ctx.client_updates[active].mean(0)


def build_aggregator(cfg, model):
    for block in model.blocks:
        if isinstance(block.ffn, base.MoEFFN):
            block.ffn = RankedFFN(block.ffn)
    model.register_forward_pre_hook(set_lengths)
    return ExpertDDOME(cfg, model)


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    cfg.ddome_anchors = choose_anchors(cfg, dataset)
    cfg.ddome_anchor_fraction = 0.30
    cfg.ddome_candidates = min(cfg.num_experts, 2)
    server = DDOMEServer(cfg, build_aggregator)
    server.state = server.model.state_dict()
    clients = DDOMEClients(cfg, dataset)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
