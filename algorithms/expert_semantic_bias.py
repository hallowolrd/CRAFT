"""FedACG with historical expert semantic bias correction (equal cohort).

Adapted from linwen81825-coder/FedACG@93ef5a8. semantic_regression.py
preserves the original CPU regression and its prior-round-only statistics.
"""
from functools import partial

import torch

import base
from semantic_regression import SemanticRegression

ALGORITHM_NAME = "expert_semantic_bias"


class ExpertSemanticBias(base.Aggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if cfg.expert_rho_mode != "uniform":
            raise ValueError("FedACG requires equal client weights")
        self.shared_step_size = float(cfg.shared_server_lr)
        self.expert_step_size = float(cfg.server_lr)
        if (self.shared_step_size, self.expert_step_size) != (1., 1.):
            raise ValueError("Full FedACG requires both server steps to be 1.0")
        if not 0 <= cfg.acg_beta < 1 or cfg.acg_prox < 0:
            raise ValueError("Invalid FedACG momentum or proximal coefficient")
        self.momentum = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
        self.groups = {}
        self.regression = {}
        self.text = not isinstance(model, base.SwitchViT)
        self.cls_pool = not isinstance(model, base.SwitchSmall8)
        self.multiple_choice = getattr(model, "multiple_choice", False)
        for name, layer in model.named_modules():
            if isinstance(layer, base.MoEFFN):
                for i, expert in enumerate(layer.experts):
                    prefix = f"{name}.experts.{i}."
                    self.groups[name, i] = [prefix + k for k, _ in expert.named_parameters()]
                    self.regression[name, i] = SemanticRegression(
                        cfg.semantic_decay, cfg.semantic_ridge, cfg.semantic_warmup,
                        cfg.semantic_strength, cfg.semantic_max_ratio)
        self.expert_keys = {k for keys in self.groups.values() for k in keys}
        if not self.groups:
            raise ValueError("Semantic correction requires MoE layers")

    @property
    def local_policy(self):
        return self

    @torch.no_grad()
    def prepare_round(self, model):
        # The broadcast model stays fixed until all local models are uploaded.
        for key, p in model.named_parameters():
            p.add_(self.momentum[key], alpha=self.cfg.acg_beta)

    def begin_client(self, model):
        self.mass = {}
        for name, layer in model.named_modules():
            if isinstance(layer, base.MoEFFN):
                self.mass[name] = layer.router.weight.new_zeros(
                    (layer.num_experts, self.cfg.num_classes), dtype=torch.float32)
                cls_only = self.cls_pool and layer is model.blocks[-1].ffn
                layer.route_observer = partial(self.observe, name, cls_only)

    def begin_batch(self, data, labels):
        if self.multiple_choice:
            labels = labels.repeat_interleave(data.shape[1])
            data = data.flatten(0, 1)
        self.labels = labels.long()
        if self.text:
            rows, cols = data.ne(0).nonzero(as_tuple=True)
            self.packed_labels = self.labels[rows]
            self.first = cols.eq(0)

    @torch.no_grad()
    def observe(self, name, cls_only, indices, gates):
        if self.text:
            indices, gates = indices[0], gates[0]
            labels = self.packed_labels
            if cls_only:
                indices, gates, labels = indices[self.first], gates[self.first], labels[self.first]
        else:
            if cls_only:
                indices, gates = indices[:, :1], gates[:, :1]
            labels = self.labels[:, None]
        # Source Top-2 gates sum to one. For Small8 use its actual Top-1 gate.
        gates = gates.float()
        if gates.shape[-1] > 1:
            gates = gates / gates.sum(-1, keepdim=True)
        bins = indices * self.cfg.num_classes + labels.unsqueeze(-1)
        self.mass[name].view(-1).scatter_add_(0, bins.flatten(), gates.flatten())

    def penalty(self, local, anchor):
        return self.cfg.acg_prox * sum(
            (p - ref.detach()).square().sum()
            for p, ref in zip(local.parameters(), anchor.parameters(), strict=True))

    def finish_client(self, model, client_id, uploads):
        for layer in model.moe_layers():
            layer.route_observer = None
        uploads.setdefault("class_mass", {})[client_id] = {
            name: mass.cpu() for name, mass in self.mass.items()}
        self.mass = {}

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        models = res_clients["models"]
        ids = res_clients["selected_clients"]
        state = server.model.state_dict()
        # Every client, including idle experts, contributes to the denominator.
        # Reuse the momentum buffers as the next round's momentum.
        for key, velocity in self.momentum.items():
            if key in self.expert_keys:
                continue
            delta = torch.zeros_like(velocity)
            for i in ids:
                delta.add_(models[i].pop(key) - state[key])
            delta.div_(len(ids))
            velocity.mul_(self.cfg.acg_beta).add_(delta)
            state[key].add_(delta)

        for group, keys in self.groups.items():
            name, expert_id = group
            hist = torch.stack([res_clients["class_mass"][i][name][expert_id] for i in ids])
            totals = hist.sum(1, keepdim=True)
            valid = totals[:, 0] > 0
            # Keep only one expert's client updates in temporary storage.
            rows = torch.stack([torch.cat([(models[i].pop(k) - state[k]).flatten()
                                           for k in keys]) for i in ids])
            raw = rows.mean(0)
            correction = torch.zeros_like(raw)
            if valid.any():
                profiles = hist[valid] / totals[valid]
                bias, _ = self.regression[group].step(
                    profiles.numpy(), rows.float().cpu()[valid].numpy(),
                    raw.float().cpu().numpy(), len(ids))
                correction = torch.from_numpy(bias).to(raw)
            sizes = [state[k].numel() for k in keys]
            for k, update in zip(keys, (raw - correction).split(sizes), strict=True):
                update = update.view_as(state[k])
                state[k].add_(update)
                self.momentum[k].mul_(self.cfg.acg_beta).add_(update)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return ExpertSemanticBias(cfg, model)


if __name__ == "__main__":
    raise SystemExit(base.main(ALGORITHM_NAME, build_aggregator))
