"""Fed-MoE (IJCAI 2025, Algorithm 1) on a shared Switch backbone.

Each client trains a single local FFN per sparse block. The server has one
main and seven routed FFNs per block. The shared backbone and head use
sample-weighted FedAvg. Only the FFNs use the expert moving averages.
"""

import copy

import numpy as np
import torch
from torch import nn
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


def set_lengths(model, args):
    # SwitchSmall8 packs the valid tokens of all sequences into a single row.
    x = args[0]
    lengths = x.ne(0).flatten(1).sum(1) if x.ndim < 4 else None
    for layer in model.moe_layers():
        layer.lengths = lengths


class ServerMoE(base.MoEFFN):
    """A private client FFN, a dense server gate fit, or top-1 + main inference."""

    def __init__(self, layer, alpha_init=0.5):
        d, n = layer.router.in_features, layer.num_experts
        # Retain the initialized bank and the base layer's diagnostic fields.
        with torch.device("meta"):
            super().__init__(d, layer.experts[0].fc1.out_features, n, 1,
                             switch_dropout=0.0 if layer.switch else None)
        self.experts = layer.experts
        if n < 2:
            raise ValueError("Fed-MoE requires one main and at least one routed expert")
        self.router = nn.Linear(d, n - 1, bias=not self.switch).to(layer.router.weight)
        self.alpha = nn.Parameter(layer.router.weight.new_tensor(alpha_init))
        self.client = self.dense = False
        self.lengths = self.response = None

    def forward(self, x, *, aux=None):
        main = self.experts[0](x)
        self.last_token_count = x.shape[0] * x.shape[1]
        if self.client:
            if aux is not None:
                aux.append(x.new_zeros(()))
            if self.collect_dispatch_counts:
                self.expert_dispatch_counts[0] += self.last_token_count
            self.last_dispatch_count = self.last_token_count
            return main

        if self.lengths is None:
            features = x.mean(1)
        else:
            features = torch.segment_reduce(x.squeeze(0), "mean", lengths=self.lengths)
        q = self.router(features).float().softmax(-1)
        if self.dense:
            self.response = q
        if self.lengths is None:
            gates = q[:, None, :].expand(-1, x.size(1), -1)
        else:
            gates = q.repeat_interleave(self.lengths, 0, output_size=x.size(1)).unsqueeze(0)
        routed = torch.zeros_like(main)
        if self.dense:
            for j, expert in enumerate(self.experts[1:]):
                routed = routed + expert(x) * gates[..., j, None]
        else:
            # Eq. 10: the selected routed expert has weight 1 when L=1.
            winner = gates.argmax(-1)
            for j, expert in enumerate(self.experts[1:]):
                mask = winner == j
                if mask.any():
                    routed[mask] = expert(x[mask])
        return main.lerp(routed, self.alpha)


class FedMoEClients(base.Clients):
    def __init__(self, cfg, dataset, personal):
        super().__init__(cfg, dataset)
        self.local_policy = self
        self.personal = personal

    def local_update(self, model_server, selected_clients, round_t):
        self.pending = iter(map(int, selected_clients))
        self.round = round_t
        return super().local_update(model_server, selected_clients, round_t)

    def prepare_round(self, model_server):
        pass

    def begin_batch(self, data, labels):
        pass

    def penalty(self, model, model_server):
        return 0.0

    def finish_client(self, model, client_i, res_clients):
        pass

    def begin_client(self, model):
        cid = next(self.pending)
        base.apply_model_state(model, self.personal.get(cid, {}))
        for layer in model.moe_layers():
            layer.client = True


class ExpertFedMoE(base.Aggregator):
    def __init__(self, cfg, model, reference):
        super().__init__(cfg, model)
        cfg.fed_moe_lambda = float(getattr(cfg, "fed_moe_lambda", 0.1))
        self.shared_step_size = base.shared_step(cfg)
        self.expert_step_size = cfg.fed_moe_lambda
        cfg.fed_moe_inner = 1  # One expert update per round, independent of gate epochs.
        cfg.fed_moe_shared_rule = "sample_weighted_fedavg_before_routing"
        cfg.fed_moe_shared_round_mix = self.shared_step_size
        cfg.fed_moe_alpha_init = float(getattr(cfg, "fed_moe_alpha_init", 0.5))
        cfg.fed_moe_alpha_lr = float(getattr(cfg, "fed_moe_alpha_lr", 1e-5))
        cfg.fed_moe_gate_lr = float(getattr(cfg, "fed_moe_gate_lr", 1e-4))
        cfg.fed_moe_gate_bs = int(getattr(cfg, "fed_moe_gate_bs", 16))
        cfg.fed_moe_gate_epochs = int(getattr(cfg, "fed_moe_gate_epochs", 2))
        if not 0 < self.expert_step_size < 1 or not 0 <= cfg.fed_moe_alpha_init <= 1:
            raise ValueError("Require 0 < fed_moe_lambda < 1 and 0 <= fed_moe_alpha_init <= 1")
        if cfg.fed_moe_gate_bs < 1 or cfg.fed_moe_gate_epochs < 1:
            raise ValueError("Fed-MoE gate batch size and epochs must be positive")
        self.gate_rng = torch.Generator().manual_seed(cfg.seed)
        self.reference = [base.move_batch_to_device(b, cfg.device) for b in reference]
        self.personal = {}
        self.layers = {}
        for i, block in enumerate(model.blocks):
            if isinstance(block.ffn, base.MoEFFN):
                block.ffn = ServerMoE(block.ffn, cfg.fed_moe_alpha_init)
                self.layers[f"blocks.{i}.ffn"] = block.ffn
        model.register_forward_pre_hook(set_lengths)
        self.optimizer = torch.optim.Adam([
            {"params": [p for layer in self.layers.values() for p in layer.router.parameters()],
             "lr": cfg.fed_moe_gate_lr},
            {"params": [layer.alpha for layer in self.layers.values()], "lr": cfg.fed_moe_alpha_lr},
        ])

    @torch.no_grad()
    def confidences(self, model, uploads):
        probe = copy.deepcopy(model).eval()
        for layer in probe.moe_layers():
            layer.client = True
        columns = []
        for state in uploads:
            base.apply_model_state(probe, state)
            columns.append(torch.cat([probe(x).float().softmax(-1).gather(1, y[:, None])
                                      for x, y in self.reference]))
        return torch.cat(columns, dim=1)

    @torch.no_grad()
    def correlations(self, model, confidence):
        # Sum the outer products (Eq. 4) over the same ordered reference set.
        responses = {key: [] for key in self.layers}
        for x, _ in self.reference:
            model(x)
            for key, layer in self.layers.items():
                responses[key].append(layer.response)
        return {key: torch.cat(q).T @ confidence for key, q in responses.items()}

    @torch.no_grad()
    def move_experts(self, correlations, uploads):
        for key, layer in self.layers.items():
            routed = correlations[key].softmax(dim=1)
            for field in layer.experts[0].state_dict():
                local = torch.stack([s[f"{key}.experts.0.{field}"] for s in uploads])
                targets = torch.cat([local.mean(0, keepdim=True),
                                     (routed @ local.flatten(1)).view(-1, *local.shape[1:])])
                for expert, target in zip(layer.experts, targets):
                    expert.state_dict()[field].lerp_(target, self.expert_step_size)

    def gate_batches(self):
        # Shuffle only the gate training views. Client confidences and server
        # responses must keep the same reference order for Eq. 4.
        for _ in range(self.cfg.fed_moe_gate_epochs):
            for x, y in self.reference:
                order = torch.randperm(len(y), generator=self.gate_rng).to(y.device)
                for idx in order.split(self.cfg.fed_moe_gate_bs):
                    yield x.index_select(0, idx), y.index_select(0, idx)

    @torch.enable_grad()
    def fit_gate(self, model):
        # Eq. 9: freeze shared parameters and all expert weights on the server.
        for x, y in self.gate_batches():
            self.optimizer.zero_grad(set_to_none=True)
            predictions = model(x)
            entropy = []
            for layer in self.layers.values():
                q = layer.response
                entropy.append(-(q * q.clamp_min(1e-12).log()).sum(1).mean())
            loss = model.loss(predictions, y) + 1e-3 * torch.stack(entropy).mean()
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                for layer in self.layers.values():
                    layer.alpha.clamp_(0, 1)

    @torch.no_grad()
    def synchronize(self, ids, uploads, correlations):
        # Eqs. 11-13: column normalization and a moving average for each client.
        for key, layer in self.layers.items():
            raw = correlations[key]
            main = (1 - layer.alpha).expand(1, len(ids))
            weights = torch.cat([main, layer.alpha * raw]).softmax(0)
            for field in layer.experts[0].state_dict():
                name = f"{key}.experts.0.{field}"
                bank = torch.stack([expert.state_dict()[field] for expert in layer.experts])
                decoded = (weights.T @ bank.flatten(1)).view(-1, *bank.shape[1:])
                for cid, state, target in zip(ids, uploads, decoded):
                    self.personal.setdefault(cid, {})[name] = target.lerp(
                        state[name], self.expert_step_size).cpu()

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        model = server.model
        ids, models = res_clients["selected_clients"], res_clients["models"]
        uploads = [models[cid] for cid in ids]
        confidence = self.confidences(model, uploads)
        # Compute server responses on the updated backbone. Exclude entire
        # sparse FFNs, including their server-only routers and mixing weights.
        prefixes = tuple(key + "." for key in self.layers)
        shared = {k: v for k, v in model.state_dict().items()
                  if v.is_floating_point() and not k.startswith(prefixes)}
        base.apply_model_state(model, base.sample_weighted_fedavg_state(
            shared, models, ids, self.cfg.sample_weights, self.shared_step_size))
        flags = [p.requires_grad for p in model.parameters()]
        training = model.training
        try:
            model.eval().requires_grad_(False)
            for layer in self.layers.values():
                layer.dense = True
                layer.router.requires_grad_(True)
                layer.alpha.requires_grad_(True)
            self.move_experts(self.correlations(model, confidence), uploads)
            self.fit_gate(model)
            self.synchronize(ids, uploads, self.correlations(model, confidence))
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            for layer in self.layers.values():
                layer.dense = False
                layer.response = None
            for p, flag in zip(model.parameters(), flags):
                p.requires_grad_(flag)
            model.train(training)
        server.state = model.state_dict()


def main():
    cfg = base.load_cfg(base.args_parser(ALGORITHM_NAME), algorithm_name=ALGORITHM_NAME)
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    reference = reserve_reference(cfg, dataset)
    server = base.Server(cfg, lambda config, model: ExpertFedMoE(config, model, reference))
    server.state = server.model.state_dict()
    clients = FedMoEClients(cfg, dataset, server.algorithm.personal)
    base.FL_train(cfg, server, clients, dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
