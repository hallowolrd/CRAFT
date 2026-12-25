"""FedACG with historical expert semantic bias correction (equal cohort).

Adapted from linwen81825-coder/FedACG@93ef5a8. SemanticRegression
preserves the original CPU regression and its prior-round-only statistics.
"""
from functools import partial

import numpy as np
import torch

import base

ALGORITHM_NAME = "expert_semantic_bias"
ALGORITHM_DEFAULTS = {
    # Full FedACG uses equal weights and unit steps for both parameter groups.
    "server_lr": 1.0,
    "shared_server_lr": 1.0,
    "shared_step_policy": "unified",
    "expert_rho_mode": "uniform",
    "acg_beta": 0.85,
    "acg_prox": 0.001,
    "semantic_decay": 0.95,
    "semantic_ridge": 0.001,
    "semantic_warmup": 10,
    "semantic_strength": 1.0,
    "semantic_max_ratio": 0.5,
}


class SemanticRegression:
    def __init__(self, decay=ALGORITHM_DEFAULTS["semantic_decay"],
                 ridge=ALGORITHM_DEFAULTS["semantic_ridge"],
                 warmup=ALGORITHM_DEFAULTS["semantic_warmup"],
                 strength=ALGORITHM_DEFAULTS["semantic_strength"],
                 max_ratio=ALGORITHM_DEFAULTS["semantic_max_ratio"]):
        if not (0 < decay <= 1 and ridge > 0 and warmup >= 1 and
                strength >= 0 and max_ratio >= 0):
            raise ValueError('Invalid expert semantic regression options')
        self.decay, self.ridge, self.warmup = decay, ridge, warmup
        self.strength, self.max_ratio = strength, max_ratio
        self.gram = self.cross = self.ref_sum = None
        self.cross_scale = 1.
        self.mass = 0.
        self.rounds = 0

    def step(self, p, y, raw, denominator, diagnose=False, out=None):
        """p/y: valid routed clients only. raw/denominator: original aggregation cohort.

        Returns a correction to subtract from the original aggregate. The
        reference q is a historical equal-client mean of routed distributions.
        Missing routes contribute zero correction, not fictitious observations.
        """
        p = np.asarray(p, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        raw = np.asarray(raw, dtype=np.float32)
        n = len(p)
        correction = np.zeros_like(raw)
        info = dict(valid=n, history=self.rounds, rank=0, ready=0,
                    drift=np.nan, r2=np.nan, ratio=0., clipped=0, cosine=1.)
        if not n:
            return correction, info
        pbar = p.mean(axis=0)
        x = p - pbar
        if diagnose:
            z = y - y.mean(axis=0)
        if self.mass > 0:
            q = self.ref_sum / self.mass
            info['drift'] = float(np.abs(pbar - q).sum() / 2)
            if self.gram is not None:
                rank = int(np.linalg.matrix_rank(self.gram))
                info['rank'] = rank
                if self.rounds >= self.warmup and rank > 0:
                    # Only C x C solve; C x D cross stores sufficient statistics.
                    a = self.gram + np.eye(len(q), dtype=np.float32) * (self.ridge * self.mass)
                    # Compute correction without materializing a C x D fitted matrix.
                    # Stored self.cross is actual_cross / self.cross_scale (lazy decay).
                    coeff = np.linalg.solve(a, (pbar - q) * (n / denominator))
                    correction = (coeff * np.float32(self.cross_scale)) @ self.cross
                    if self.strength != 1.0:
                        correction *= self.strength
                    if not np.isfinite(correction).all():
                        raise FloatingPointError('Nonfinite semantic correction')
                    info['ready'] = 1
                    raw_norm = float(np.linalg.norm(raw))
                    norm = float(np.linalg.norm(correction))
                    limit = self.max_ratio * raw_norm
                    if norm > limit and norm > 0:
                        correction *= limit / norm
                        norm = limit
                        info['clipped'] = 1
                    info['ratio'] = norm / max(raw_norm, 1e-12)
                    if diagnose:
                        pred = (np.linalg.solve(a, x.T).T * np.float32(self.cross_scale)) @ self.cross
                        sst = float(np.sum(z * z))
                        if sst > 1e-20:
                            info['r2'] = 1. - float(np.sum((z - pred) ** 2)) / sst
                        corrected = raw - correction
                        norms = raw_norm * float(np.linalg.norm(corrected))
                        if norms > 1e-20:
                            info['cosine'] = float(np.dot(raw, corrected) / norms)

        # Observe only after computing this round's correction/held-out diagnostics.
        # A singleton has no within-round contrast; it contributes only to q.
        if self.gram is None:
            self.gram = np.zeros((p.shape[1], p.shape[1]), dtype=np.float32)
            self.cross = np.zeros((p.shape[1], y.shape[1]), dtype=np.float32)
            self.ref_sum = np.zeros(p.shape[1], dtype=np.float32)
            self.cross_scale = 1.
        if self.cross_scale < 1e-6:
            # Materialize the decayed cross once every ~log(1e-6)/log(decay) rounds.
            self.cross *= np.float32(self.cross_scale)
            self.cross_scale = 1.
        self.gram *= self.decay
        self.cross_scale *= self.decay
        self.ref_sum *= self.decay
        self.mass = self.decay * self.mass + 1.
        self.ref_sum += pbar
        if n >= 2:
            self.gram += (x.T @ x) / n
            # x has zero mean across clients, so x.T @ (y - y.mean(0)) == x.T @ y.
            # actual_cross_new = decay * actual_old + x.T @ y / n
            #                  = cross_scale * (cross_old + x.T @ y / (n * cross_scale)).
            scaled_x = x.T * np.float32(1.0 / (n * self.cross_scale))
            if out is not None and out.shape == (p.shape[1], y.shape[1]):
                np.matmul(scaled_x, y, out=out)
                self.cross += out
            else:
                self.cross += scaled_x @ y
            if np.any(x):
                self.rounds += 1
        return correction, info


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
