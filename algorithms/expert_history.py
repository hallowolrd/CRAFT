"""CRAFT history ablation and optional lagged transfer feedback.

--history_mode fixed --beta 0/0.85/1.1 are H1/H2/H3. H4 uses
--history_mode scale --beta 0.85. Fixed beta=1 reproduces ExpertCRAFT.
Use --history_mode matched for H6 or random_null for H7.
Adaptive beta=1+gain*EMA(cos(previous q, new-client mean)), clipped to
[0,2]. Positive feedback increases retention. This is an experimental rule.
history.csv reports unscaled norms; projection drift measures the change
from CRAFT including numerical pseudoinverse truncation.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import base


def matched_controls(U, pinv, c, q, original, seed, random_null):
    """Match the norm on this trajectory. Fall back explicitly on degenerate groups."""
    if q.norm() <= 1e-12:
        return original, "no_history"
    if not random_null:
        if c.norm() <= 1e-12:
            return original, "zero_current"
        return c * (original.norm() / c.norm()), "matched"
    generator = torch.Generator(device=U.device).manual_seed(seed)
    r = torch.randn(c.shape, generator=generator, device=c.device, dtype=c.dtype)
    raw = r
    r = raw - pinv @ (U @ raw)
    if r.norm() <= 1e-6 * (r.numel() ** .5):
        return original, "empty_null"
    candidate = c + r * (q.norm() / r.norm())
    # pinv may discard small singular values in wide FP32 groups.
    if (U @ (candidate - original)).norm() > 1e-5 or not torch.isclose(
            candidate.norm(), original.norm(), rtol=1e-5, atol=1e-7):
        # Keep even the row-space components discarded by the baseline pinv.
        # A reduced QR basis also spans all rows when U is rank deficient.
        basis = torch.linalg.qr(U.T, mode="reduced").Q
        fixed = basis @ (basis.T @ original)
        r = raw - basis @ (basis.T @ raw)
        if r.norm() > 1e-6 * (r.numel() ** .5):
            candidate = fixed + r * ((original - fixed).norm() / r.norm())
            if (U @ (candidate - original)).norm() <= 1e-5 and torch.isclose(
                    candidate.norm(), original.norm(), rtol=1e-5, atol=1e-7):
                return candidate, "random_null_qr"
        return original, "numerical_fallback"
    return candidate, "random_null"


class ExpertHistory(base.ExpertAggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if self.expert_rho_mode != "sample_count":
            raise ValueError("Use --expert_rho_mode sample_count")
        self.previous_q = {}
        self.ema = {}
        self.rows = []

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows.clear()
        super().aggregate(server, res_clients)
        if getattr(self.cfg, "dir_res", None):
            with (Path(self.cfg.dir_res) / "history.csv").open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.rows[0].keys())
                if not f.tell():
                    writer.writeheader()
                writer.writerows(self.rows)

    def aggregate_expert(self, ctx):
        g, key = ctx.client_updates, ctx.group_key
        norms = torch.linalg.vector_norm(g, dim=1)
        if not torch.isfinite(norms).all():
            raise FloatingPointError(key)
        active = norms > 0
        n = int(active.sum())
        h = self._normalized_reference_direction(ctx.previous_update, g.size(1), g)
        prev = self.previous_q.get(key)
        fresh = g.new_tensor([i not in ctx.previous_client_ids for i in ctx.client_ids],
                             dtype=torch.bool) & active
        score = None
        if prev is not None and fresh.any():
            a = (ctx.weights * fresh) @ g
            denom = a.norm() * prev.norm()
            if denom > 1e-12:
                score = float(((a @ prev) / denom).clamp(-1, 1))
                decay = self.cfg.history_decay
                self.ema[key] = decay * self.ema.get(key, 0.) + (1-decay) * score

        mode = self.cfg.history_mode
        beta = self.cfg.beta
        if mode == "adaptive":
            beta = min(2., max(0., 1. + self.cfg.history_gain * self.ema.get(key, 0.)))
        drift = residual = energy = coverage = None
        status = "baseline"
        if n < 2:
            # Preserve the baseline's bypass. Only the global scale control
            # scales a single usable row.
            original = self._solve_layer_group_update(g, ctx.weights, ctx.previous_update)
            status = "bypass"
            c = original
            q = torch.zeros_like(h)
            self.previous_q.pop(key, None)
            d = original * beta if mode == "scale" else original
        else:
            U = g[active] / norms[active, None]
            rho = self._normalize_client_weights(ctx.weights[active])
            pinv = torch.linalg.pinv(U)
            c = pinv @ rho
            projected = pinv @ (U @ h)
            q = h - projected
            original = h + pinv @ (rho - U @ h)
            if mode == "scale":
                d = beta * original
            elif mode in ("matched", "random_null"):
                seed = self.cfg.seed + ctx.round_id * 1000000 + ctx.block_id * 10000
                seed += 2 * ctx.expert_id + int(ctx.fc_name == "fc2")
                d, status = matched_controls(U, pinv, c, q, original, seed, mode == "random_null")
            elif beta == 1.:
                d = original
            else:
                d = c + beta * q
            self.previous_q[key] = q.detach()
            coverage = float(projected.square().sum())
            energy = float(q.square().sum() / original.square().sum().clamp_min(1e-30))
            drift = float((U @ (d - original)).norm())
            residual = float((U @ d - rho).norm())
        length = float(d.norm())
        if not math.isfinite(length):
            raise FloatingPointError(key)
        self.rows.append(dict(round=ctx.round_id, group=key, mode=mode, beta=beta,
                              usable=n, new_usable=int(fresh.sum()), transfer=score,
                              ema=self.ema.get(key), current_norm=float(c.norm()),
                              history_norm=float(q.norm()), baseline_history_energy=energy,
                              coverage=coverage, projection_drift=drift, residual=residual,
                              norm=length))
        if mode in ("matched", "random_null"):
            self.rows[-1].update(beta=None, status=status, baseline_norm=float(original.norm()),
                                 norm_error=float((d.norm() - original.norm()).abs()))
        return d


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--history_mode", choices=["fixed", "scale", "adaptive", "matched", "random_null"], default="fixed")
    p.add_argument("--beta", type=float)
    p.add_argument("--history_decay", type=float, default=.9)
    p.add_argument("--history_gain", type=float, default=1.)
    args, sys.argv[1:] = p.parse_known_args()
    if args.history_mode in ("adaptive", "matched", "random_null") and args.beta is not None:
        p.error("omit --beta for this mode")
    if args.beta is None:
        args.beta = .85 if args.history_mode == "scale" else 1.
    if not (0 <= args.history_decay < 1 and all(math.isfinite(x) and x >= 0
                                                for x in (args.beta, args.history_gain))):
        p.error("expected decay in [0,1), finite nonnegative beta and gain")
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_history")
    cfg.update(vars(args))
    base.run_experiment(cfg, ExpertHistory)


if __name__ == "__main__":
    main()
