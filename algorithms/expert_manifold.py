"""R5-R7 expert aggregation. See README_manifold.md for the controlled comparisons."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F

import base
from expert_craft import ExpertCRAFT
from manifold_ops import (EPS, Sphere, independent_step, joint_step, row_basis,
                          shuffle_pairs, subspace_step)

MODES = ("R5-A", "R5-B", "R5-C", "R5-D", "R6-B", "R6-C", "R6-D", "R7-A", "R7-B", "R7-C")
DECAYED = {"R5-C", "R5-D", "R6-C", "R6-D"}


class PairCounter:
    """One observer per client/block. No model tensors or training RNG are changed."""
    def __init__(self):
        self.enabled = False
        self.total = None

    @torch.no_grad()
    def __call__(self, selected):
        if not self.enabled:
            return
        i, j = selected.unbind(-1)
        a, b = torch.minimum(i, j), torch.maximum(i, j)
        # Upper triangle of a 4 x 4 matrix in lexicographic order.
        index = (3*a - a*(a-1)//2 + b-a-1).reshape(-1)
        if self.total is None:
            self.total = index.new_zeros(6)
        self.total.scatter_add_(0, index, torch.ones_like(index))


def enable_pairs(layer, inputs):
    layer.route_observer.enabled = layer.training


def attach_pairs(model, state, prefix, metadata):
    if model.training and not prefix:
        state.manifold_pairs = {
            b: block.ffn.route_observer.total for b, block in enumerate(model.blocks)
            if isinstance(block.ffn, base.MoEFFN)
        }


class DirectionBank:
    """CPU memory for one FC. Entries outside the window are for return diagnostics only."""
    def __init__(self, clients, width):
        self.directions = torch.empty(clients, width, dtype=torch.float16, device="cpu")
        self.last = [-1] * clients
        self.lengths = [0.] * clients

    def record(self, t, key, ids, norms, U, returns, joint):
        # R6 must keep FC directions and pair counts from the same client visit.
        # An inactive FC has zero scale on that visit; R5 keeps the last usable row.
        active = [cid for cid, length in zip(ids, norms) if length > 0]
        if joint:
            for cid in ids:
                self.lengths[cid] = 0.
        if not active:
            return
        ix = torch.tensor(active, device="cpu")
        prior = [j for j, cid in enumerate(active) if self.last[cid] >= 0]
        if prior:
            old = self.directions.index_select(0, ix[prior]).to(U)
            cosines = F.cosine_similarity(old, U[prior], dim=1).clamp(-1, 1).tolist()
            for j, score in zip(prior, cosines):
                cid = active[j]
                returns.append(dict(round=t, group=key, client=cid,
                                    history_age=t-self.last[cid], history_return_cosine=score))
        self.directions.index_copy_(0, ix, U.to(device="cpu", dtype=torch.float16))
        for cid, length in zip(ids, norms):
            if length > 0:
                self.last[cid] = t
                self.lengths[cid] = length

    def read(self, ids, like):
        # For R6, never read uninitialised rows for an inactive expert.
        valid = [j for j, cid in enumerate(ids) if self.lengths[cid] > 0]
        if len(valid) == len(ids):
            ix = torch.tensor(ids, dtype=torch.long, device="cpu")
            return self.directions.index_select(0, ix).to(device=like.device)
        rows = self.directions.new_zeros(len(ids), self.directions.size(1))
        if valid:
            ix = torch.tensor([ids[j] for j in valid], device="cpu")
            rows.index_copy_(0, torch.tensor(valid, device="cpu"), self.directions.index_select(0, ix))
        return rows.to(device=like.device)


def write_rows(folder, name, rows):
    if rows and folder:
        with (Path(folder) / name).open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            if not f.tell():
                writer.writeheader()
            writer.writerows(rows)


def read_schedule(path, keys, rounds, seed, cap):
    schedule = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            index = (int(row["round"]), row["group"])
            angle = float(row["rotation_angle"])
            if (row["mode"] != "R5-C" or int(row["seed"]) != seed or index in schedule
                    or not 0 <= angle <= cap):
                raise ValueError(f"Invalid R5-C schedule at {index}")
            schedule[index] = angle
    if set(schedule) != {(t, key) for t in range(rounds) for key in keys}:
        raise ValueError("R5-C schedule does not match rounds and groups")
    return schedule


class ExpertManifold(ExpertCRAFT):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.mode = cfg.manifold_mode
        self.window = int(getattr(cfg, "history_window", 10))
        self.decay = float(getattr(cfg, "memory_decay", .9)) if self.mode in DECAYED else 1.
        self.cap = float(getattr(cfg, "max_angle", .1))
        if self.mode not in MODES or self.expert_rho_mode != "sample_count" or getattr(
                cfg, "expert_diagnostics", False):
            raise ValueError("Use an R5-R7 mode, sample_count and no legacy diagnostics")
        if not (self.window > 0 and 0 < self.decay <= 1 and 0 <= self.cap <= math.pi/2):
            raise ValueError("Require window > 0, decay in (0,1] and angle in [0,pi/2]")
        self.banks = {}
        self.subspaces = {}
        self.pair_memory = {}
        self.solutions = {}
        self.blocks = {}
        self.sample_mass = list(map(float, cfg.sample_weights))
        for gid in self.expert_group_ids:
            group = self.groups[gid]
            b, _ = base.parse_expert_group_key(group["key"])
            self.blocks.setdefault(b, []).append(group)
        self.replay = None
        if getattr(cfg, "r5c_replay", None):
            if self.mode != "R5-D":
                raise ValueError("--r5c_replay only applies to R5-D")
            keys = [self.groups[j]["key"] for j in self.expert_group_ids]
            self.replay = read_schedule(cfg.r5c_replay, keys, cfg.T + 1, cfg.seed, self.cap)
        if self.mode.startswith("R6"):
            for layer in model.moe_layers():
                if layer.top_k != 2 or layer.num_experts != 4:
                    raise ValueError("R6 requires four experts and Top-2 routing")
                if getattr(layer, "route_observer", None) is not None:
                    raise ValueError("MoE route observer already in use")
                layer.route_observer = PairCounter()
                layer.register_forward_pre_hook(enable_pairs)
            model.register_state_dict_post_hook(attach_pairs)

    def _start(self, key, g, weights, ids):
        lengths = g.norm(dim=1)
        if not torch.isfinite(lengths).all():
            raise FloatingPointError(key)
        active = lengths > 0
        U = g[active] / lengths[active, None]
        prev = self.previous_expert_updates.get(key)
        row = dict(round=self.round_id, group=key, mode=self.mode, seed=self.cfg.seed,
                   usable=len(U), status="ok", cached=0, history_age=None,
                   conflict_before=None, conflict_after=None, pair_conflict_before=None,
                   pair_conflict_after=None, pair_shuffle_rate=None, grassmann_distance=None,
                   rank=None, rotation_angle=0., replay_angle=None, replay_miss=0,
                   history_retained_cosine=None,
                   projection_drift=0., norm_error=0., baseline_norm=None, norm=None)
        if not self.mode.startswith("R7"):
            if key not in self.banks:
                self.banks[key] = DirectionBank(self.cfg.m, g.size(1))
            self.banks[key].record(self.round_id, key, ids, lengths.tolist(), U,
                                   self.returns, joint=self.mode.startswith("R6"))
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
        if self.mode.startswith("R6"):
            return self.solutions.pop(key)
        sphere, d, row = self._start(key, ctx.client_updates, ctx.weights, ctx.client_ids)
        if self.mode.startswith("R7"):
            previous = self.subspaces.pop(key, None)
            if sphere is not None and sphere.radius > EPS:
                basis = row_basis(sphere.U)
                row["rank"] = basis.size(1)
                if row["status"] == "ok":
                    if previous is None:
                        row["status"] = "no_previous_q"
                    else:
                        old, last_q = previous
                        d, angle, status, distance = subspace_step(
                            sphere, old.to(d), basis, last_q.to(d), self.mode, self.cap)
                        row.update(status=status, rotation_angle=angle, grassmann_distance=distance)
                # Save only the applied null component, never the previous row-space part.
                self.subspaces[key] = (basis.cpu(), (sphere.q + (d - sphere.d)).cpu())
        elif row["status"] == "ok":
            bank = self.banks[key]
            ids, weights, age = self._absent(dict(enumerate(bank.last)), ctx.client_ids, d)
            row.update(cached=len(ids), history_age=age)
            replay = None if self.replay is None else self.replay[ctx.round_id, key]
            if not ids and not replay:
                row["status"] = "no_cache"
            else:
                seed = None
                if self.mode == "R5-D":
                    seed = (self.cfg.seed + ctx.round_id * 1000000 + ctx.block_id * 10000
                            + 2 * ctx.expert_id + int(ctx.fc_name == "fc2"))
                history = F.normalize(bank.read(ids, d).to(d), dim=1)
                d, angle, status, before, after = independent_step(
                    sphere, history, weights, self.cap, mean=self.mode == "R5-A",
                    random_seed=seed, replay=replay)
                row.update(status=status, rotation_angle=angle,
                           conflict_before=before, conflict_after=after)
        if self.replay is not None:
            # After the trajectories separate an expert may have no sphere on R5-D
            # (e.g. only one nonzero upload). Preserve CRAFT's bypass and flag it.
            row["replay_angle"] = self.replay[ctx.round_id, key]
            row["replay_miss"] = int(row["rotation_angle"] != row["replay_angle"])
        return self._finish(sphere, d, row)

    def _joint_block(self, block, groups, ids, server, uploads):
        # Prepare one block at a time. base.ExpertAggregator will do the sole
        # shared aggregation, parameter write and history update.
        device = next(server.model.parameters()).device
        spheres, baseline, rows, experts = [], [], [], []
        for group in groups:
            key = group["key"]
            g = self._stack_group_updates(group, uploads, server.state, ids, device)
            weights = self._make_selected_client_weights(self.sample_mass, ids, g)
            sphere, d, row = self._start(key, g, weights, ids)
            del g
            spheres.append(sphere)
            baseline.append(d)
            rows.append(row)
            experts.append(base.parse_expert_group_key(key)[1])

        memory = self.pair_memory.setdefault(block, {})
        past, weights, age = self._absent({i: v[0] for i, v in memory.items()}, ids, d)
        # Store the randomized pairing once per historical visit, not once per query.
        for i in ids:
            data = getattr(uploads[i], "manifold_pairs", None)
            if data is None or data.get(block) is None:
                raise ValueError(f"Missing Top-2 counts for block {block}, client {i}")
            counts = data[block].tolist()
            if len(counts) != 6 or min(counts) < 0 or sum(counts) == 0:
                raise ValueError("Invalid Top-2 pair counts")
            used = counts
            if self.mode == "R6-D":
                rng = random.Random(f"{self.cfg.seed}:{self.round_id}:{block}:{i}")
                used = shuffle_pairs(counts, rng)
            memory[i] = self.round_id, used, used != counts

        steps, angles = baseline, [0.] * len(rows)
        status = "no_cache"
        before = after = rate = None
        if past and any(row["status"] == "ok" for row in rows):
            counts = d.new_tensor([memory[i][1] for i in past])
            pair_weights = weights[:, None] * counts / counts.sum(1, keepdim=True)
            rate = sum(memory[i][2] for i in past) / len(past)
            banks = [self.banks[row["group"]] for row in rows]
            scales = d.new_tensor([[bank.lengths[i] for bank in banks] for i in past])
            histories = [bank.read(past, d) for bank in banks]
            steps, angles, status, before, after = joint_step(
                spheres, baseline, histories, scales, experts, pair_weights, self.cap)
        for row, sphere, step, angle in zip(rows, spheres, steps, angles):
            if row["status"] == "ok":
                row["status"] = "zero_tangent" if status == "ok" and angle == 0 else status
            row.update(cached=len(past), history_age=age, rotation_angle=angle,
                       pair_conflict_before=before, pair_conflict_after=after,
                       pair_shuffle_rate=rate)
            self.solutions[row["group"]] = self._finish(sphere, step, row)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows, self.returns = [], []
        if self.mode.startswith("R6"):
            ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
            for b, groups in self.blocks.items():
                self._joint_block(b, groups, ids, server, res_clients["models"])
        super().aggregate(server, res_clients)
        if self.solutions or len(self.rows) != len(self.expert_group_ids):
            raise RuntimeError("Incomplete manifold aggregation")
        folder = getattr(self.cfg, "dir_res", None)
        write_rows(folder, "manifold.csv", self.rows)
        write_rows(folder, "history_returns.csv", self.returns)
        fallback = sum(row["status"] != "ok" for row in self.rows) / len(self.rows)
        write_rows(folder, "manifold_rounds.csv", [
            dict(round=self.round_id - 1, mode=self.mode, fallback_rate=fallback,
                 replay_misses=sum(row["replay_miss"] for row in self.rows),
                 returns=len(self.returns), history_return_cosine=(
                     sum(r["history_return_cosine"] for r in self.returns)/len(self.returns)
                     if self.returns else None))])


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--manifold_mode", required=True, choices=MODES)
    parser.add_argument("--history_window", type=int, default=10)
    parser.add_argument("--memory_decay", type=float, default=.9)
    parser.add_argument("--max_angle", type=float, default=.1)
    parser.add_argument("--r5c_replay", help="Replay R5-C manifold.csv angles on eligible R5-D groups")
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_manifold")
    cfg.update(vars(args))
    if args.manifold_mode not in DECAYED:
        cfg.memory_decay = 1.
    base.run_experiment(cfg, ExpertManifold)


if __name__ == "__main__":
    main()

