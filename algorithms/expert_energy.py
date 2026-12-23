"""Isolated E7 controls and per-layer FC energy experiments. See EXPERIMENTS.md."""
import argparse
import math
import sys
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

import base
from expert_e2 import ExpertE2
from expert_manifold import EPS, TOL, independent_step

VARIANTS = tuple(f"e{i}" for i in range(14, 21)) + ("e7_lr",)
MIXED = {"e16", "e17"}
JOINT = {"e19", "e20"}


def collect_gate(total, top_k, module, inputs, logits):
    # Match MoEFFN's raw, unrenormalized Top-K probabilities.
    probs = logits.detach().float().softmax(-1).to(logits.dtype)
    values, idx = probs.topk(top_k)
    for e in range(len(total)):
        selected = idx == e
        mass = (values * selected).sum(-1)[selected.any(-1)]
        total[e].add_(mass.sum(dtype=torch.float32))


class DualClients(base.Clients):
    """Capture raw gate mass alongside the existing E7 backward statistic."""
    def local_update(self, model_server, selected_clients, round_t):
        ids = list(map(int, selected_clients))
        result = dict(selected_clients=ids, raw_gate_mass={})
        for cid in ids:
            totals, handles = {}, []
            try:
                # Functions keep their captured accumulator in the local deepcopy.
                for i, block in enumerate(model_server.blocks):
                    layer = block.ffn
                    if isinstance(layer, base.MoEFFN):
                        total = totals[i] = torch.zeros(layer.num_experts, device=self.device)
                        def record(module, inputs, output, total=total, k=layer.top_k):
                            collect_gate(total, k, module, inputs, output)
                        handles.append(layer.router.register_forward_hook(record))
                one = super().local_update(model_server, [cid], round_t)
            finally:
                for handle in handles:
                    handle.remove()
            for key, value in one.items():
                if key != "selected_clients":
                    result.setdefault(key, {}).update(value)
            result["raw_gate_mass"][cid] = {i: t.tolist() for i, t in totals.items()}
        return result


@dataclass
class Part:
    sphere: object
    d: torch.Tensor
    row: dict
    history: torch.Tensor
    weights: torch.Tensor
    mass: float

    def loss(self, d):
        return self.weights @ (self.history @ d).clamp_max(0).square()


def energy(vectors):
    return sum(x.square().sum() for x in vectors)


def joint_step(parts, weighted, cap):
    """One shared tangent projection and one backtracking decision per block/FC."""
    if not parts:
        return
    total = sum(p.mass for p in parts)
    coeffs = [p.mass / total if weighted and total else 1 / len(parts) for p in parts]
    q = [p.sphere.q for p in parts]
    radius2 = energy(q)
    baseline = energy([p.d for p in parts])
    gradients = []
    for p, w in zip(parts, coeffs):
        scores = p.history @ p.d
        descent = (p.weights * (-scores).clamp_min(0)) @ p.history
        gradients.append(w * p.sphere.null(descent))
        p.row.update(joint_weight=w, conflict_before=float(p.loss(p.d)))
    radial = sum(x @ g for x, g in zip(q, gradients)) / radius2
    tangent = [g - radial * x for x, g in zip(q, gradients)]
    length = energy(tangent).sqrt()
    before = sum(w * p.row["conflict_before"] for p, w in zip(parts, coeffs))
    status, angle, after = "zero_tangent", 0., before
    if length > EPS:
        status = "no_descent"
        for k in range(6):
            a = cap / 2**k
            scale = radius2.sqrt() * math.sin(a) / length
            new_q = [math.cos(a) * x + scale * v for x, v in zip(q, tangent)]
            trial = [p.d + (y - x) for p, x, y in zip(parts, q, new_q)]
            loss = float(sum(w * p.loss(d) for p, w, d in zip(parts, coeffs, trial)))
            if not math.isfinite(loss) or loss >= before:
                continue
            if abs(float(energy(new_q) / radius2) - 1) > TOL:
                continue
            if abs(float(energy(trial) / baseline) - 1) > TOL:
                continue
            if any(p.sphere.errors(d)[0] > TOL for p, d in zip(parts, trial)):
                continue
            status, angle, after = "ok", a, loss
            for p, d in zip(parts, trial):
                p.d = d
                p.row["backtracking_steps"] = k
            break
    error = abs(float(energy([p.d for p in parts]) / baseline) - 1)
    for p in parts:
        p.row.update(status=status, rotation_angle=angle, joint_before=before,
                     joint_after=after, joint_energy_error=error,
                     conflict_after=float(p.loss(p.d)))


class Energy(ExpertE2):
    def __init__(self, cfg, model):
        self.variant = cfg.ablation
        if self.variant not in VARIANTS:
            raise ValueError(self.variant)
        super().__init__(cfg, model)
        cfg.route_mode = "gradient"
        cfg.collect_route_pairs = False
        cfg.effective_expert_rho_mode = "route_mass" if self.variant == "e17" else "gradient_route_mass"
        cfg.history_stat = "route_mass" if self.variant == "e16" else "gradient_route_mass"
        if self.variant == "e14":
            self.cap = cfg.max_angle = 0.
        self.beta = getattr(cfg, "radius_beta", 1.)
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("radius_beta must be finite and nonnegative")
        self.groups_by_fc = {}
        for i in self.expert_group_ids:
            group = self.groups[i]
            key = group["key"]
            block, _ = base.parse_expert_group_key(key)
            self.groups_by_fc.setdefault((block, key.rsplit(".", 1)[1]), []).append(group)

    def summary_lines(self):
        return super().summary_lines()[:-1] + [
            f"{self.variant}: alignment={'gate' if self.variant == 'e17' else 'gradient'}, "
            f"history={'gate' if self.variant == 'e16' else 'gradient'}"
        ]

    def aggregate(self, server, res_clients):
        self.pending = {}
        self.uploads, self.current = res_clients, server.state
        try:
            super().aggregate(server, res_clients)
            if self.pending:
                raise RuntimeError("Unconsumed joint update")
        finally:
            self.uploads = self.current = None

    def _history_mass(self, ctx, bank):
        if self.variant == "e16":
            ctx = replace(ctx, route_mass=self.uploads["raw_gate_mass"])
        elif self.variant == "e17":
            ctx = replace(ctx, route_mass=self.uploads["expert_route_mass"])
        return super()._history_mass(ctx, bank)

    def aggregate_expert(self, ctx):
        if self.variant == "e17":
            ctx = replace(ctx, route_mass=self.uploads["raw_gate_mass"])
        if self.variant not in JOINT:
            return super().aggregate_expert(ctx)
        # Base writes each FC in sequence. Solve all siblings on the first call,
        # using the untouched round-start model, then return each result once.
        if ctx.group_key not in self.pending:
            self._solve_fc(ctx)
        return self.pending.pop(ctx.group_key)

    def _solve_fc(self, first):
        items, active = [], []
        for group in self.groups_by_fc[first.block_id, first.fc_name]:
            key = group["key"]
            _, expert = base.parse_expert_group_key(key)
            g = first.client_updates if key == first.group_key else self._stack_group_updates(
                group, self.uploads["models"], self.current, first.client_ids, first.client_updates.device)
            ctx = replace(first, group_key=key, expert_id=expert, client_updates=g,
                          previous_update=self.previous_expert_updates.get(key))
            masses = [self._route_value(ctx, cid) for cid in ctx.client_ids]
            if any(not math.isfinite(x) or x < 0 for x in masses):
                raise ValueError(key)
            sphere, d, row = self._start(key, g, g.new_tensor(masses), ctx.client_ids)
            row.update(requested_angle=self.cap, task_mass=sum(masses), joint_weight=None,
                       joint_before=None, joint_after=None, joint_energy_error=None)
            bank = self.banks[key]
            mass = self._history_mass(ctx, bank)
            part = Part(sphere, d, row, None, None, sum(masses))
            items.append(part)
            if row["status"] == "ok":
                ids, weights, age = self._absent(bank.last, ctx.client_ids, d, mass)
                row.update(cached=len(ids), history_age=age)
                if ids:
                    part.history = F.normalize(bank.read(ids, d), dim=1)
                    part.weights = weights
                    active.append(part)
                else:
                    row["status"] = "no_cache"
        joint_step(active, self.variant == "e20", self.cap)
        for p in items:
            self.pending[p.row["group"]] = self._finish(p.sphere, p.d, p.row)

    def _make_sphere(self, key, U, rho, ids, prev):
        s = super()._make_sphere(key, U, rho, ids, prev)
        if self.variant == "e18" and s.radius > EPS and self.beta:
            block, expert = base.parse_expert_group_key(key)
            values = [self.uploads["expert_route_mass"][cid][block] for cid in ids]
            totals = list(map(sum, zip(*values)))
            ratio = (totals[expert] + EPS) / (sum(totals)/len(totals) + EPS)
            scale = ratio ** (self.beta / 2)
            trial = s.d + (scale - 1) * s.q
            if s.errors(trial)[0] <= TOL:
                s.original = s.d
                s.d, s.q = trial, scale * s.q
                s.radius = float(s.q.norm())
        return s

    def _step(self, sphere, history, weights, row):
        if self.variant != "e15":
            return super()._step(sphere, history, weights, row)
        # Same matched-distance protocol as B2, here using E7 statistics.
        target, angle, status, before, _ = independent_step(sphere, history, weights, self.cap)
        d = sphere.d
        distance = (target - d).norm()
        row.update(match_angle=angle, match_distance=float(distance))
        if not angle:
            return d, 0., status, before, before
        descent = (weights * (-(history @ d)).clamp_min(0)) @ history
        descent -= torch.linalg.pinv(sphere.U, rtol=1e-6) @ (sphere.U @ descent)
        size = descent.norm()
        if size <= EPS:
            return d, 0., "zero_direction", before, before
        candidate = d + distance * (descent / size)
        loss = float(weights @ (history @ candidate).clamp_max(0).square())
        return candidate, 0., "matched", before, loss

    def _finish(self, sphere, d, row):
        row.update(mode=self.variant.upper())
        row.setdefault("match_angle", None)
        row.setdefault("match_distance", None)
        initial = getattr(sphere, "original", sphere.d) if sphere else d
        row["original_norm"] = float(initial.norm())
        row["step_distance"] = float((d - initial).norm())
        row["original_projection_drift"] = float((sphere.U @ (d - initial)).norm()) if sphere else 0.
        return super()._finish(sphere, d, row)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--variant", required=True, type=str.lower, choices=VARIANTS)
    parser.add_argument("--radius_beta", type=float)
    parser.add_argument("--history_window", type=int, default=10)
    parser.add_argument("--memory_decay", type=float, default=.9)
    parser.add_argument("--max_angle", type=float, default=.35)
    opts, sys.argv[1:] = parser.parse_known_args()
    if opts.radius_beta is not None and opts.variant != "e18":
        parser.error("--radius_beta applies only to E18")
    args = base.args_parser()
    cfg = base.load_cfg(args, algorithm_name="expert_" + opts.variant)
    cfg.ablation = opts.variant
    cfg.history_window, cfg.memory_decay = opts.history_window, opts.memory_decay
    cfg.max_angle = opts.max_angle
    if opts.variant == "e18":
        cfg.radius_beta = 1. if opts.radius_beta is None else opts.radius_beta
    if opts.variant == "e7_lr":
        cfg.server_lr = .1047
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, Energy)
    clients = (DualClients if opts.variant in MIXED else base.Clients)(cfg, dataset)
    base.FL_train(cfg, server, clients, dataset)


if __name__ == "__main__":
    main()
