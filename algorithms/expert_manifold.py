"""R5-B/C and controlled history, direction and norm ablations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

import base
from expert_craft import ExpertCRAFT
from manifold_ops import (EPS, GEOMETRY, geometry_step, Sphere, euclidean_step, independent_step,
                          mean_alignment_step, random_sphere_step)

MODES = ("R5-B", "R5-C", "D2", "D3", "D4") + GEOMETRY
REPLAY = ("D3", "D4")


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


def read_schedule(path, groups, rounds, seed, cap):
    """Require a complete, unambiguous A5 schedule including round zero."""
    groups = set(groups)
    schedule = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"round", "group", "seed", "mode", "rotation_angle"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing replay columns in {path}")
        for row in reader:
            t, group = int(row["round"]), row["group"]
            angle = float(row["rotation_angle"])
            if (row["mode"] != "R5-C" or int(row["seed"]) != seed
                    or not 0 <= t < rounds or group not in groups
                    or not 0 <= angle <= cap or (t, group) in schedule):
                raise ValueError(f"Invalid or duplicate replay row {reader.line_num} in {path}")
            schedule[t, group] = angle
    if len(schedule) != rounds * len(groups):
        raise ValueError(f"Incomplete angle replay in {path}")
    return schedule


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
        self.mode = cfg.manifold_mode
        self.window = int(getattr(cfg, "history_window", 10))
        self.decay = float(getattr(cfg, "memory_decay", .9)) if self.mode != "R5-B" else 1.
        self.cap = float(getattr(cfg, "max_angle", .1))
        if self.mode not in MODES or self.expert_rho_mode != "sample_count":
            raise ValueError("Require a supported manifold mode and sample_count")
        if not (self.window > 0 and 0 < self.decay <= 1 and 0 <= self.cap <= math.pi/2):
            raise ValueError("Require window > 0, decay in (0,1] and angle in [0,pi/2]")
        replay = getattr(cfg, "angle_replay", None)
        if bool(replay) != (self.mode in REPLAY):
            raise ValueError("--angle_replay is required only for D3 and D4")
        self.schedule = None
        if replay:
            if self.mode == "D4" and self.cap >= math.pi/2:
                raise ValueError("D4 requires max_angle < pi/2")
            keys = [self.groups[i]["key"] for i in self.expert_group_ids]
            self.schedule = read_schedule(replay, keys, cfg.T + 1, cfg.seed, self.cap)
        self.banks = {}
        self.sample_mass = list(map(float, cfg.sample_weights))

    def _start(self, key, g, weights, ids):
        lengths = g.norm(dim=1)
        if not torch.isfinite(lengths).all():
            raise FloatingPointError(key)
        active = lengths > 0
        U = g[active] / lengths[active, None]
        prev = self.previous_expert_updates.get(key)
        row = dict(round=self.round_id, group=key, mode=self.mode, seed=self.cfg.seed,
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
        h = self._normalized_reference_direction(prev, g.size(1), g)
        sphere = Sphere(U, self._normalize_client_weights(weights[active]), h)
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
        row["correction_norm"] = float((d - sphere.d).norm()) if sphere else 0.
        if self.mode in GEOMETRY:
            # M1 can change the row-space component too. Measure the angle of
            # the actual null component, not the entire displaced vector.
            row["rotation_angle"] = 0.
            if sphere is not None and sphere.radius > EPS and row["status"] == "ok":
                delta = d - sphere.d
                q_new = sphere.q + (sphere.null(delta) if self.mode == "M1" else delta)
                if float(q_new.norm()) > EPS:
                    cosine = F.cosine_similarity(sphere.q, q_new, dim=0, eps=EPS)
                    row["history_retained_cosine"] = float(cosine.clamp(-1, 1))
                    row["rotation_angle"] = math.acos(row["history_retained_cosine"])
                else:
                    row["history_retained_cosine"] = row["rotation_angle"] = None
        self.rows.append(row)
        return d

    def _absent(self, last, selected, like):
        ages = {i: self.round_id - t for i, t in sorted(last.items())
                if i not in selected and t >= 0 and 1 <= self.round_id - t <= self.window}
        weights = like.new_tensor([self.sample_mass[i]*self.decay**age for i, age in ages.items()])
        if not len(ages) or weights.sum() <= 0:
            return [], weights, None
        weights = weights / weights.sum()
        return list(ages), weights, float(weights @ like.new_tensor(list(ages.values())))

    def aggregate_expert(self, ctx):
        key = ctx.group_key
        sphere, d, row = self._start(key, ctx.client_updates, ctx.weights, ctx.client_ids)
        requested = self.schedule[self.round_id, key] if self.schedule is not None else self.cap
        row["requested_angle"] = requested
        row["accepted_budget_angle"] = None
        if row["status"] == "ok":
            bank = self.banks[key]
            ids, weights, age = self._absent(bank.last, ctx.client_ids, d)
            row.update(cached=len(ids), history_age=age)
            history = F.normalize(bank.read(ids, d), dim=1) if ids else None
            if self.mode in REPLAY:
                if self.mode == "D3":
                    # Stable across processes and independent of model/training RNG.
                    tag = f"D3:{self.cfg.seed}:{self.round_id}:{key}".encode()
                    seed = int.from_bytes(hashlib.sha256(tag).digest()[:8], "big")
                    d, angle, status = random_sphere_step(sphere, requested, seed)
                elif history is None:
                    angle, status = 0., "no_cache"
                else:
                    d, angle, status = euclidean_step(sphere, history, weights, requested)
                row.update(rotation_angle=angle, status=status)
                if history is not None:
                    def loss(x):
                        return float(weights @ (history @ x).clamp_max(0).square())
                    row.update(conflict_before=loss(sphere.d), conflict_after=loss(d))
            elif history is None:
                row["status"] = "no_cache"
            else:
                if self.mode in GEOMETRY:
                    d, angle, status, before, after = geometry_step(
                        sphere, history, weights, self.cap, self.mode)
                else:
                    step = mean_alignment_step if self.mode == "D2" else independent_step
                    d, angle, status, before, after = step(sphere, history, weights, self.cap)
                row["accepted_budget_angle"] = angle
                row.update(status=status, rotation_angle=angle,
                           conflict_before=before, conflict_after=after)
                if angle > 0:
                    row["backtracking_steps"] = round(math.log2(self.cap / angle))
                elif status == "no_descent":
                    row["backtracking_steps"] = 5
        if self.schedule is not None:
            row["replay_miss"] = int(row["rotation_angle"] != requested)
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
    parser.add_argument("--manifold_mode", required=True, choices=MODES)
    parser.add_argument("--history_window", type=int, default=10)
    parser.add_argument("--memory_decay", type=float, default=.9)
    parser.add_argument("--max_angle", type=float, default=.1)
    parser.add_argument("--angle_replay", "--angle-replay", help="A5 manifold.csv for D3/D4")
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_manifold")
    cfg.update(vars(args))
    if args.manifold_mode == "R5-B":
        cfg.memory_decay = 1.
    base.run_experiment(cfg, ExpertManifold)


if __name__ == "__main__":
    main()
