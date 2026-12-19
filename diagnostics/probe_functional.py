"""D1. Replay FC2 alternatives on a copy while training unmodified ExpertCRAFT."""
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms"))
sys.path.insert(0, str(ROOT))
import base
from expert_craft import ExpertCRAFT
from expert_history import matched_controls
from diagnostics.expert_diagnostics import isolated


def write_rows(cfg, name, rows):
    if not rows:
        return
    with (Path(cfg.dir_res) / name).open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        if not f.tell():
            w.writeheader()
        w.writerows(rows)


def batches(dataset, selected, count, seed, device):
    # Held out from this round only. Never inspect the official test split.
    ids = [int(j) for i, indices in dataset["split_dict"]["train"].items()
           if int(i) not in selected for j in indices]
    if len(ids) < 2 * count:
        raise ValueError("D1 needs 2 * diag_images samples outside this round's clients")
    chosen = np.random.default_rng(seed).choice(ids, 2 * count, replace=False)
    torch.random.default_generator.manual_seed(seed)
    for part in np.split(chosen, 2):
        x, y = torch.utils.data.default_collate([dataset["train"][int(j)] for j in part])
        yield x.to(device), y.to(device), part.tolist()


def collect(model, images):
    """Collect [a*z, a] on the actual routed tokens, including the bias column."""
    routed, handles = {}, []

    def attach(ffn, prefix):
        probabilities = []

        def logits(module, inputs, out):
            probabilities[:] = [out.float().softmax(-1).to(out.dtype)]

        def observe(indices):
            for e in range(ffn.num_experts):
                mask = (indices == e).any(-1)
                key = f"{prefix}.experts.{e}.fc2"
                routed[key] = probabilities[0][..., e][mask].unsqueeze(1)

        def capture(key):
            def hook(module, inputs):
                routed[key] = F.pad(inputs[0], (0, 1), value=1.) * routed[key]
            return hook

        handles.append(ffn.router.register_forward_hook(logits))
        ffn.route_observer = observe
        for e, expert in enumerate(ffn.experts):
            key = f"{prefix}.experts.{e}.fc2"
            handles.append(expert.fc2.register_forward_pre_hook(capture(key)))

    for name, module in model.named_modules():
        if isinstance(module, base.MoEFFN):
            attach(module, name)
    try:
        model(images)
    finally:
        for handle in handles:
            handle.remove()
        for module in model.moe_layers():
            del module.route_observer
    return routed


def response(delta, z):
    width = z.shape[1] - 1
    outputs = delta.numel() // (width + 1)
    weight = delta[:-outputs].view(outputs, width)
    return F.linear(z, torch.cat((weight, delta[-outputs:, None]), 1)).flatten()


def cosine(a, b):
    denom = a.norm() * b.norm()
    return float((a @ b) / denom) if denom > 1e-12 else None


def geometry(c, q):
    a, b = c.square().sum(), q.square().sum()
    return dict(cosine=cosine(c, q), history_energy=float(b/(a+b)) if a+b > 0 else None,
                cancellation=float(-2*(c @ q)/(a+b)) if a+b > 0 else None)


class FunctionalProbe(ExpertCRAFT):
    def __init__(self, cfg, model, dataset):
        super().__init__(cfg, model)
        self.dataset = dataset
        self.probing = False

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        t = self.round_id
        if t % self.cfg.diag_every and t != self.cfg.T:
            return super().aggregate(server, res_clients)
        ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        device = next(server.model.parameters()).device
        seed = self.cfg.seed + t * 1000000
        with isolated(device):
            (x, _, cal), (v, y, val) = batches(
                self.dataset, set(ids), self.cfg.diag_images, seed, device)
            model = copy.deepcopy(server.model).eval()
            self.features = collect(model, x)
            self.start = model.state_dict()
            self.states = {k: {} for k in ("current", "matched", "random_null", "functional")}
            self.groups_log, self.clients_log = [], []
            self.probing = True
            try:
                super().aggregate(server, res_clients)
                losses = []
                for name, patch in [("craft", {}), *self.states.items()]:
                    model.load_state_dict({**server.state, **patch})
                    loss = F.cross_entropy(model(v), y).item()
                    if not losses:
                        baseline = loss
                    losses.append(dict(round=t, candidate=name, loss=loss,
                                       delta_vs_craft=loss-baseline, calibration_ids=cal, eval_ids=val))
                write_rows(self.cfg, "d1_losses.csv", losses)
                write_rows(self.cfg, "d1_groups.csv", self.groups_log)
                write_rows(self.cfg, "d1_clients.csv", self.clients_log)
            finally:
                self.probing = False
                self.features = self.start = self.states = None

    def aggregate_expert(self, ctx):
        original = super().aggregate_expert(ctx)
        if not self.probing or ctx.fc_name != "fc2":
            return original
        key = ctx.group_key
        g = ctx.client_updates
        norms = g.norm(dim=1)
        active = norms > 0
        z = self.features[key]
        row = dict(round=ctx.round_id, group=key, usable=int(active.sum()), tokens=len(z),
                   param_cosine=None, param_history_energy=None, param_cancellation=None,
                   func_cosine=None, func_history_energy=None, func_cancellation=None,
                   matched_status="bypass", random_status="bypass", functional_status="bypass")
        self.groups_log.append(row)
        if int(active.sum()) < 2:
            return original
        U = g[active] / norms[active, None]
        pinv = torch.linalg.pinv(U)
        c = pinv @ self._normalize_client_weights(ctx.weights[active])
        h = self._normalized_reference_direction(ctx.previous_update, g.size(1), g)
        q = h - pinv @ (U @ h)
        row.update({"param_"+k: v for k, v in geometry(c, q).items()})
        seed = self.cfg.seed + ctx.round_id*1000000 + ctx.block_id*10000 + 2*ctx.expert_id + 1
        variants = {"current": c}
        for name, field in (("matched", "matched_status"), ("random_null", "random_status")):
            variants[name], row[field] = matched_controls(U, pinv, c, q, original, seed,
                                                           name == "random_null")
        weight, bias = self.start[key+".weight"], self.start[key+".bias"]
        if len(z):
            # Exact empirical inner products, without materializing a covariance.
            cq, qq = response(c, z), response(q, z)
            row.update({"func_"+k: v for k, v in geometry(cq, qq).items()})
            for j in active.nonzero().flatten().tolist():
                self.clients_log.append(dict(round=ctx.round_id, group=key, client=ctx.client_ids[j],
                                             param_cosine=cosine(g[j], q),
                                             func_cosine=cosine(response(g[j], z), qq)))
            # Only the replay candidate uses a diagonal approximation.
            m = z.square().mean(0)
            scale = (m / m.mean().clamp_min(1e-12) + 0.1).sqrt()
            L = torch.cat((scale[:-1].repeat(weight.shape[0]), scale[-1].expand_as(bias)))
            prev = None if ctx.previous_update is None else ctx.previous_update * L
            variants["functional"] = self._solve_layer_group_update(g * L, ctx.weights, prev) / L
            row["functional_status"] = "diagonal"
        else:
            row["functional_status"] = "no_tokens"
        for name, d in variants.items():
            for suffix, start, delta in ((".weight", weight, d[:weight.numel()]),
                                         (".bias", bias, d[weight.numel():])):
                self.states[name][key+suffix] = start - self.expert_step_size * delta.view_as(start)
        return original


def run(cfg):
    cfg.diag_every = int(getattr(cfg, "diag_every", 10))
    cfg.diag_images = int(getattr(cfg, "diag_images", 64))
    if cfg.diag_every < 1 or cfg.diag_images < 1 or getattr(cfg, "expert_diagnostics", False):
        raise ValueError("Use positive --diag_every and --diag_images, leave --expert_diagnostics off")
    if base.resolve_expert_rho_mode(cfg) != "sample_count":
        raise ValueError("D1 requires --expert_rho_mode sample_count")
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, lambda c, m: FunctionalProbe(c, m, dataset))
    base.FL_train(cfg, server, base.Clients(cfg, dataset), dataset)


def main():
    run(base.load_cfg(base.args_parser(), algorithm_name="probe_functional"))


if __name__ == "__main__":
    main()
