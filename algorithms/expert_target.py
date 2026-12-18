"""Expert-specific CRAFT targets from within-client FC1+FC2 relative norms.

T1: --target_mode uniform. T2: --target_mode column --gamma 1.
T3/T4: --target_mode balanced --gamma 0.5/1. gamma=0 in either
strength-based mode restores the original sample_count target.
Allocation is per MoE block. Record fallback reasons in targets.csv.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import base


def allocate(strength, p, support, mode, gamma):
    """CPU float64, rows=clients, columns=experts. None means use baseline."""
    if not torch.isfinite(strength).all() or not torch.isfinite(p).all():
        raise FloatingPointError("Nonfinite allocation inputs")
    if gamma == 0:
        return None, "baseline"
    if not support.any(0).all() or not support.any(1).all():
        return None, "empty_support"
    p = p / p.sum()
    scores = strength / strength.sum(1, keepdim=True).clamp_min(1e-30)
    # Column offsets prevent overflow without changing either allocation.
    log_scores = (scores + 1e-12).log().masked_fill(~support, -torch.inf)
    kernel = p[:, None] * ((log_scores - log_scores.amax(0)) * gamma).exp()
    if not (kernel.sum(0) > 0).all():
        return None, "empty_column"
    R = kernel / kernel.sum(0)
    if mode == "column":
        return R, "column"
    goal = p * strength.size(1)
    for _ in range(300):
        R *= (goal / R.sum(1).clamp_min(1e-300))[:, None]
        R /= R.sum(0).clamp_min(1e-300)
        if max(float((R.sum(1)-goal).abs().max()), float((R.sum(0)-1).abs().max())) < 1e-8:
            return R, "balanced"
    return None, "infeasible_or_not_converged"


class ExpertTarget(base.ExpertAggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if self.expert_rho_mode != "sample_count":
            raise ValueError("Use --expert_rho_mode sample_count")
        self.targets = {}

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        p = torch.tensor([self.cfg.sample_weights[i] for i in ids], dtype=torch.float64)
        p /= p.sum()
        self.targets.clear()
        self.rows = []
        if self.cfg.target_mode != "uniform" and self.cfg.gamma != 0:
            # Only retain scalar norms across groups, never the full update matrix.
            layers = {}
            for gid in self.expert_group_ids:
                group = self.groups[gid]
                b, e = base.parse_expert_group_key(group["key"])
                fc = group["key"].rsplit(".", 1)[1]
                g = self._stack_group_updates(group, res_clients["models"], server.state,
                                               ids, next(server.model.parameters()).device)
                layers.setdefault(b, {})[e, fc] = torch.linalg.vector_norm(g, dim=1)
                del g
            for b, groups in layers.items():
                norms = torch.stack([groups[e, fc] for e in range(self.cfg.num_experts)
                                     for fc in ("fc1", "fc2")], dim=1)
                norms = norms.reshape(len(ids), -1, 2).cpu().double()
                if not torch.isfinite(norms).all():
                    raise FloatingPointError(f"Nonfinite norms in block {b}")
                # Enforce identical support to avoid silently breaking the row
                # budgets when CRAFT masks unusable rows separately for each FC.
                if ((norms[:, :, 0] > 0) != (norms[:, :, 1] > 0)).any():
                    self.targets[b] = None, "fc_mask_mismatch"
                else:
                    self.targets[b] = allocate(norms.norm(dim=2), p, norms[:, :, 0] > 0,
                                               self.cfg.target_mode, self.cfg.gamma)
        super().aggregate(server, res_clients)
        if getattr(self.cfg, "dir_res", None):
            with (Path(self.cfg.dir_res) / "targets.csv").open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.rows[0].keys())
                if not f.tell():
                    w.writeheader()
                w.writerows(self.rows)

    def aggregate_expert(self, ctx):
        weights = ctx.weights
        R, status = self.targets.get(ctx.block_id, (None, "baseline"))
        if self.cfg.target_mode == "uniform":
            weights = torch.ones_like(weights)
            status = "uniform"
        elif R is not None:
            weights = R[:, ctx.expert_id].to(ctx.weights)
        g = ctx.client_updates
        mask = torch.linalg.vector_norm(g, dim=1) > 0
        tv = None
        if mask.any():
            original = self._normalize_client_weights(ctx.weights[mask])
            actual = self._normalize_client_weights(weights[mask])
            tv = float((original - actual).abs().sum() / 2)
        d = self._solve_layer_group_update(g, weights, ctx.previous_update)
        if not torch.isfinite(d).all():
            raise FloatingPointError(ctx.group_key)
        self.rows.append(dict(round=ctx.round_id, group=ctx.group_key, status=status,
                              usable=int(mask.sum()), target_tv=tv, norm=float(d.norm())))
        return d


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--target_mode", choices=["uniform", "column", "balanced"], default="balanced")
    p.add_argument("--gamma", type=float, default=1.)
    args, sys.argv[1:] = p.parse_known_args()
    if not math.isfinite(args.gamma) or args.gamma < 0:
        p.error("gamma must be nonnegative and finite")
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_target")
    cfg.update(vars(args))
    base.run_experiment(cfg, ExpertTarget)


if __name__ == "__main__":
    main()
