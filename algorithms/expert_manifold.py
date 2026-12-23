"""E7: task-gradient-weighted FC alignment and spherical history correction."""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

import base
from expert_craft import ExpertCRAFT

EPS = 1e-12
TOL = 1e-5


class Sphere:
    """A CRAFT solution and its fixed-projection, fixed-norm history sphere."""

    def __init__(self, U, rho, h):
        self.U = U
        self.pinv = torch.linalg.pinv(U)
        self.q = self.null(h)
        self.radius = float(self.q.norm())
        # Match base.py's evaluation order even when pinv truncates small singular values.
        self.d = h + self.pinv @ (rho - U @ h)

    def null(self, x):
        return x - self.pinv @ (self.U @ x)

    def tangent(self, x):
        if self.radius <= EPS:
            return torch.zeros_like(x)
        y = self.null(x)
        return y - self.q * ((y @ self.q) / self.q.square().sum())

    def rotate(self, unit_tangent, angle):
        if angle == 0:
            return self.d
        return (self.d + (math.cos(angle) - 1) * self.q
                + (self.radius * math.sin(angle)) * unit_tangent)

    def errors(self, d):
        drift = float((self.U @ (d - self.d)).norm())
        relative = float((d.norm() - self.d.norm()).abs()) / max(float(self.d.norm()), EPS)
        return drift, relative

    def valid(self, d):
        drift, relative = self.errors(d)
        return drift <= TOL and relative <= TOL


def independent_step(sphere, history, weights, cap):
    """Backtrack along the sphere until negative conflict strictly decreases."""
    scores = history @ sphere.d

    def loss(s):
        return float(weights @ s.clamp_max(0).square())

    before = loss(scores)
    angle, status = 0., "no_descent"
    candidate = sphere.d
    coeff = weights * (-scores).clamp_min(0)
    tangent = sphere.tangent(coeff @ history)
    size = float(tangent.norm())
    if size <= EPS:
        status = "zero_tangent"
    else:
        unit = tangent / size
        for k in range(6):
            a = cap / (2 ** k)
            proposal = sphere.rotate(unit, a)
            trial = history @ proposal
            if loss(trial) < before and sphere.valid(proposal):
                candidate, angle, status = proposal, a, "ok"
                break
    return candidate, angle, status, before, loss(history @ candidate)


class DirectionBank:
    """One independently owned CPU FP16 row per recently active client."""
    def __init__(self, window):
        self.window = window
        self.last = {}
        self.directions = {}

    def record(self, t, ids, norms, U):
        expired = [i for i, previous in self.last.items() if t - previous > self.window]
        for i in expired:
            del self.last[i], self.directions[i]
        active = [cid for cid, length in zip(ids, norms) if length > 0]
        if active:
            rows = U.detach().to(device="cpu", dtype=torch.float16)
            for cid, direction in zip(active, rows, strict=True):
                # A view would keep the whole batch alive after other clients expire.
                if cid in self.directions:
                    self.directions[cid].copy_(direction)
                else:
                    self.directions[cid] = direction.clone()
                self.last[cid] = t
        return len(expired)

    def read(self, ids, like):
        return torch.stack([self.directions[i] for i in ids]).to(like)


def write_rows(folder, name, rows):
    if rows and folder:
        with (Path(folder) / name).open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            if not f.tell():
                writer.writeheader()
            writer.writerows(rows)


class ExpertManifold(ExpertCRAFT):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.window = int(getattr(cfg, "history_window", 10))
        self.decay = float(getattr(cfg, "memory_decay", .9))
        self.cap = float(getattr(cfg, "max_angle", .35))
        if self.expert_rho_mode != "sample_count":
            raise ValueError("Require expert_rho_mode=sample_count")
        if not (self.window > 0 and 0 < self.decay <= 1 and 0 <= self.cap <= math.pi/2):
            raise ValueError("Require window > 0, decay in (0,1] and angle in [0,pi/2]")
        self.banks = {}
        self.route_history = {}
        cfg.ablation = "e7"
        cfg.collect_route_mass = True
        cfg.route_mode = "gradient"
        cfg.effective_expert_rho_mode = "gradient_route_mass"
        cfg.collect_route_pairs = False

    def summary_lines(self):
        return super().summary_lines() + [
            "E7: gradient-weighted expert alignment and time-decayed gradient history"
        ]

    def _make_sphere(self, key, U, rho, ids, prev):
        h = self._normalized_reference_direction(prev, U.size(1), U)
        return Sphere(U, rho, h)

    def _step(self, sphere, history, weights, row):
        return independent_step(sphere, history, weights, self.cap)

    def _start(self, key, g, weights, ids):
        lengths = g.norm(dim=1)
        if not torch.isfinite(lengths).all():
            raise FloatingPointError(key)
        active = lengths > 0
        U = g[active] / lengths[active, None]
        prev = self.previous_expert_updates.get(key)
        row = dict(round=self.round_id, group=key, mode="E7", seed=self.cfg.seed,
                   usable=len(U), status="ok", cached=0, history_age=None,
                   conflict_before=None, conflict_after=None, rotation_angle=0.,
                   history_retained_cosine=None, requested_angle=None, replay_miss=0,
                   backtracking_steps=None, aggregation_time_s=None,
                   projection_drift=0., norm_error=0., baseline_norm=None, norm=None)
        if key not in self.banks:
            self.banks[key] = DirectionBank(self.window)
        bank = self.banks[key]
        expired = bank.record(self.round_id, ids, lengths.tolist(), U)
        row.update(cache_entries=len(bank.last), expired_entries=expired,
                   cache_bytes=len(bank.last) * g.size(1) * 2)
        if len(U) < 2:
            row["status"] = "bypass"
            return None, self._solve_layer_group_update(g, weights, prev), row
        sphere = self._make_sphere(key, U, self._normalize_client_weights(weights[active]), ids, prev)
        if sphere.radius <= EPS:
            row["status"] = "no_history"
        elif self.cap == 0:
            row["status"] = "disabled"
        return sphere, sphere.d, row

    def _finish(self, sphere, d, row):
        if not torch.isfinite(d).all():
            raise FloatingPointError(row["group"])
        row["norm"] = float(d.norm())
        row["baseline_norm"] = float(sphere.d.norm()) if sphere else row["norm"]
        if sphere is not None:
            row["projection_drift"], row["norm_error"] = sphere.errors(d)
            if sphere.radius > EPS:
                row["history_retained_cosine"] = float(F.cosine_similarity(
                    sphere.q, sphere.q + (d - sphere.d), dim=0).clamp(-1, 1))
        # Keep the original E7 manifold.csv schema.
        row.update(match_angle=None, match_distance=None,
                   step_distance=float((d - sphere.d).norm()) if sphere else 0.)
        self.rows.append(row)
        return d

    def _history_mass(self, ctx, bank):
        # Update even on bypass rounds. Match the timestamp of the last
        # nonzero direction and discard masses when their directions expire.
        previous = self.route_history.get(ctx.group_key, {})
        mass = {}
        for cid, timestamp in bank.last.items():
            if timestamp == self.round_id:
                value = ctx.route_mass[cid][ctx.block_id][ctx.expert_id]
                mass[cid] = value
            else:
                mass[cid] = previous[cid]
        self.route_history[ctx.group_key] = mass
        return mass

    def _absent(self, last, selected, like, mass):
        # E7 excludes all selected clients, including those with zero FC updates.
        ages = {i: self.round_id - t for i, t in sorted(last.items())
                if i not in selected and t >= 0 and 1 <= self.round_id - t <= self.window}
        weights = like.new_tensor([mass[i]*self.decay**age for i, age in ages.items()])
        if not len(ages) or weights.sum() <= 0:
            return [], weights, None
        weights = weights / weights.sum()
        return list(ages), weights, float(weights @ like.new_tensor(list(ages.values())))

    def aggregate_expert(self, ctx):
        key = ctx.group_key
        if ctx.route_mass is None:
            raise ValueError(f"Missing gradient route mass for {key}")
        masses = [ctx.route_mass[cid][ctx.block_id][ctx.expert_id] for cid in ctx.client_ids]
        if any(not math.isfinite(m) or m < 0 for m in masses):
            raise ValueError(f"Invalid gradient route mass for {key}")
        # Preserve client order until _start filters out zero updates.
        weights = ctx.client_updates.new_tensor(masses)
        sphere, d, row = self._start(key, ctx.client_updates, weights, ctx.client_ids)
        bank = self.banks[key]
        mass = self._history_mass(ctx, bank)
        row["requested_angle"] = self.cap
        if row["status"] == "ok":
            ids, weights, age = self._absent(bank.last, ctx.client_ids, d, mass)
            row.update(cached=len(ids), history_age=age)
            history = F.normalize(bank.read(ids, d), dim=1) if ids else None
            if history is None:
                row["status"] = "no_cache"
            else:
                d, angle, status, before, after = self._step(sphere, history, weights, row)
                row.update(status=status, rotation_angle=angle,
                           conflict_before=before, conflict_after=after)
                if angle > 0:
                    row["backtracking_steps"] = round(math.log2(self.cap / angle))
                elif status == "no_descent":
                    row["backtracking_steps"] = 5
        return self._finish(sphere, d, row)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows = []
        device = next(server.model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        super().aggregate(server, res_clients)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        for row in self.rows:
            row["aggregation_time_s"] = elapsed
        if len(self.rows) != len(self.expert_group_ids):
            raise RuntimeError("Incomplete manifold aggregation")
        folder = getattr(self.cfg, "dir_res", None)
        write_rows(folder, "manifold.csv", self.rows)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--history_window", type=int, default=10)
    parser.add_argument("--memory_decay", type=float, default=.9)
    parser.add_argument("--max_angle", type=float, default=.35)
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_e7")
    cfg.update(vars(args))
    base.run_experiment(cfg, ExpertManifold)


if __name__ == "__main__":
    main()
