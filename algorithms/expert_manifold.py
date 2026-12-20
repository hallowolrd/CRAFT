"""R5-C and its no-decay ablation R5-B."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

import base
from expert_craft import ExpertCRAFT
from manifold_ops import EPS, Sphere, independent_step

MODES = ("R5-B", "R5-C")


class DirectionBank:
    """Last usable unit direction per client for one expert FC group."""
    def __init__(self, clients, width):
        self.directions = torch.empty(clients, width, dtype=torch.float16, device="cpu")
        self.last = [-1] * clients

    def record(self, t, ids, norms, U):
        active = [cid for cid, length in zip(ids, norms) if length > 0]
        if not active:
            return
        ix = torch.tensor(active, device="cpu")
        self.directions.index_copy_(0, ix, U.to(device="cpu", dtype=torch.float16))
        for cid in active:
            self.last[cid] = t

    def read(self, ids, like):
        ix = torch.tensor(ids, dtype=torch.long, device="cpu")
        return self.directions.index_select(0, ix).to(like)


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
        self.decay = float(getattr(cfg, "memory_decay", .9)) if self.mode == "R5-C" else 1.
        self.cap = float(getattr(cfg, "max_angle", .1))
        if self.mode not in MODES or self.expert_rho_mode != "sample_count":
            raise ValueError("Use R5-B or R5-C with sample_count")
        if not (self.window > 0 and 0 < self.decay <= 1 and 0 <= self.cap <= math.pi/2):
            raise ValueError("Require window > 0, decay in (0,1] and angle in [0,pi/2]")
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
                   history_retained_cosine=None,
                   projection_drift=0., norm_error=0., baseline_norm=None, norm=None)
        if key not in self.banks:
            self.banks[key] = DirectionBank(self.cfg.m, g.size(1))
        self.banks[key].record(self.round_id, ids, lengths.tolist(), U)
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
        self.rows.append(row)
        return d

    def _absent(self, last, selected, like):
        ages = {i: self.round_id - t for i, t in last.items()
                if i not in selected and t >= 0 and 1 <= self.round_id - t <= self.window}
        weights = like.new_tensor([self.sample_mass[i]*self.decay**age for i, age in ages.items()])
        if not len(ages) or weights.sum() <= 0:
            return [], weights, None
        weights = weights / weights.sum()
        return list(ages), weights, float(weights @ like.new_tensor(list(ages.values())))

    def aggregate_expert(self, ctx):
        key = ctx.group_key
        sphere, d, row = self._start(key, ctx.client_updates, ctx.weights, ctx.client_ids)
        if row["status"] == "ok":
            bank = self.banks[key]
            ids, weights, age = self._absent(dict(enumerate(bank.last)), ctx.client_ids, d)
            row.update(cached=len(ids), history_age=age)
            if not ids:
                row["status"] = "no_cache"
            else:
                history = F.normalize(bank.read(ids, d), dim=1)
                d, angle, status, before, after = independent_step(
                    sphere, history, weights, self.cap)
                row.update(status=status, rotation_angle=angle,
                           conflict_before=before, conflict_after=after)
        return self._finish(sphere, d, row)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows = []
        super().aggregate(server, res_clients)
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
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_manifold")
    cfg.update(vars(args))
    if args.manifold_mode == "R5-B":
        cfg.memory_decay = 1.
    base.run_experiment(cfg, ExpertManifold)


if __name__ == "__main__":
    main()
