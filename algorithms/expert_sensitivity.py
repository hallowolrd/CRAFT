"""S/A/P/E controls for CRAFT. See README_sensitivity.md for definitions."""
import argparse
import csv
from functools import partial
import math
from pathlib import Path
import sys

import torch

import base
from expert_craft import ExpertCRAFT
from expert_geometry import EPS, RIDGE, RoutedMoments
from expert_riemannian import geodesic_metric, expand_scale

FIXED = {"S1": .67, "S2": .50, "S3": .80}
POWERS = {"P1": .5, "P2": 1.25, "P3": 1.5}
FC1 = {"A2", "E1", "E2", "E3"}
MODES = (*FIXED, "S4", "A1", "A2", *POWERS, "E1", "E2", "E3")
RETENTION = .9


def gelu_prime(x):
    """Derivative of base.DenseFFN's exact (non-tanh) GELU."""
    return .5 * (1 + (x / math.sqrt(2)).erf()) + x * (-.5 * x.square()).exp() / math.sqrt(2*math.pi)


class ExpertMoments(RoutedMoments):
    """Reuse the router observation hooks. Each local copy owns its buffers."""

    def __init__(self, layer, mode):
        self.fc1 = mode in FC1
        self.fc2 = mode != "E1"
        self.input_width = layer.experts[0].fc1.in_features
        self.first = self.pending = None
        super().__init__(layer)
        if self.fc1:
            for i, expert in enumerate(layer.experts):
                expert.fc1.register_forward_hook(partial(self.observe_first, i))

    def observe_first(self, i, module, inputs, out):
        if self.probs is not None:
            self.pending = (i, inputs[0].detach(), out.detach())

    @torch.no_grad()
    def capture(self, i, module, inputs):
        if self.probs is None:
            return
        if not self.fc1:
            return super().capture(i, module, inputs)
        # MoEFFN invokes the two linear layers consecutively on the same tokens.
        if self.pending is None or self.pending[0] != i:
            raise RuntimeError("FC1/FC2 token order mismatch")
        _, x, s = self.pending
        self.pending = None
        if self.first is None:
            self.first = self.total.new_zeros(self.total.size(0), self.input_width + self.width)
        mask = (self.selected == i).any(-1)
        gate = self.probs[..., i][mask].float()[:, None]
        self.first[i, :self.input_width].add_((x.float() * gate).square().sum(0))
        self.first[i, self.input_width:].add_((gelu_prime(s.float()) * gate).square().sum(0))
        if self.fc2:
            self.total[i, :-1].add_((inputs[0].float() * gate).square().sum(0))
        self.total[i, -1].add_(gate.square().sum())

    def packed(self):
        if self.total is None or (self.fc1 and self.first is None):
            raise ValueError("Missing local training observations")
        if not self.fc1:
            return self.total
        # E1 needs only the common squared gate mass from the FC2 buffer.
        return torch.cat((self.first, self.total if self.fc2 else self.total[:, -1:]), dim=1)


def attach_statistics(model, state, prefix, metadata):
    if not prefix and model.training:
        # The server can be in train mode when taking an initial state_dict.
        layers = [(i, b.ffn.route_observer) for i, b in enumerate(model.blocks)
                  if isinstance(b.ffn, base.MoEFFN)]
        if any(observer.total is not None for _, observer in layers):
            state.expert_moments = {i: obs.packed() for i, obs in layers}


def fc1_diagonal(stats, w2_norm_sq, input_width):
    """Separable first-order FC1 sensitivity in [weight.flatten(), bias] order."""
    mass = stats[-1]
    inputs = stats[:input_width] / mass
    deriv = stats[input_width:input_width + w2_norm_sq.numel()] / mass
    hidden = deriv * w2_norm_sq
    return torch.cat((torch.outer(hidden, inputs).flatten(), hidden))


def regularize(moment, mode):
    diag = moment / moment.mean().clamp_min(EPS) + RIDGE
    if mode in POWERS:
        powered = diag.pow(POWERS[mode])
        # Match G1's trace, including the homogeneous coordinate.
        return powered * (diag.mean() / powered.mean())
    if mode in ("A1", "A2"):
        return diag / diag.mean()
    return diag


class ExpertSensitivity(ExpertCRAFT):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.mode = cfg.sensitivity_mode
        if self.mode not in MODES:
            raise ValueError(self.mode)
        if self.expert_rho_mode != "sample_count" or getattr(cfg, "expert_diagnostics", False):
            raise ValueError("Use sample_count and disable expert_diagnostics")
        self.rows = []
        self.sums = {}
        self.downstream = {}
        self.previous_metric = {}
        if self.mode not in FIXED:
            for layer in model.moe_layers():
                ExpertMoments(layer, self.mode)
            model.register_state_dict_post_hook(attach_statistics)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows.clear()
        try:
            if self.mode not in FIXED:
                blocks = {b: block.ffn for b, block in enumerate(server.model.blocks)
                          if isinstance(block.ffn, base.MoEFFN)}
                ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
                for cid in ids:
                    stats = getattr(res_clients["models"][cid], "expert_moments", None)
                    if stats is None or stats.keys() != blocks.keys():
                        raise ValueError(f"Missing expert statistics for client {cid}")
                    for b, values in stats.items():
                        if b not in self.sums:
                            self.sums[b] = torch.zeros_like(values)
                        self.sums[b].add_(values)
                for b, layer in blocks.items():
                    total = self.sums[b]
                    if not torch.isfinite(total).all() or (total < 0).any():
                        raise FloatingPointError(f"Invalid block {b} statistics")
                    if self.mode in FC1:
                        # Read the common round-start FC2 before any server update.
                        for i, expert in enumerate(layer.experts):
                            self.downstream[b, i] = expert.fc2.weight.float().square().sum(0)
            super().aggregate(server, res_clients)
        finally:
            self.sums.clear()
            self.downstream.clear()
        if self.rows and getattr(self.cfg, "dir_res", None):
            with (Path(self.cfg.dir_res) / "sensitivity.csv").open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                if not f.tell():
                    w.writeheader()
                w.writerows(self.rows)

    def aggregate_expert(self, ctx):
        original = super().aggregate_expert(ctx)
        key = ctx.group_key
        first = ctx.fc_name == "fc1"
        enabled = (self.mode in FC1) if first else (self.mode != "E1")
        g = ctx.client_updates
        n = int((g.norm(dim=1) > 0).sum())
        row = dict(round=ctx.round_id, group=key, mode=self.mode, usable=n,
                   status="ok", baseline_norm=float(original.norm()), norm=None,
                   norm_ratio=None, cosine=None, route_mass_sq=None, metric_mean=None,
                   functional_norm=None, response_before=None, response_after=None,
                   transport_cosine=None)
        d = original
        if not enabled:
            row["status"] = "unchanged"
        elif n < 2:
            row["status"] = "bypass"
        elif row["baseline_norm"] <= EPS:
            row["status"] = "zero_baseline"
        elif self.mode in FIXED:
            d = original * FIXED[self.mode]
        else:
            d = self.adjust(ctx, original, row)
        if row["status"] != "ok":
            self.previous_metric.pop(key, None)
        if not torch.isfinite(d).all():
            raise FloatingPointError(key)
        row["norm"] = float(d.norm())
        if row["baseline_norm"] > EPS:
            row["norm_ratio"] = row["norm"] / row["baseline_norm"]
            if row["norm"] > EPS:
                row["cosine"] = float(torch.nn.functional.cosine_similarity(original, d, dim=0).clamp(-1, 1))
        self.rows.append(row)
        return d

    def adjust(self, ctx, original, row):
        key = ctx.group_key
        g = ctx.client_updates
        stats = self.sums[ctx.block_id][ctx.expert_id].to(g)
        row["route_mass_sq"] = float(stats[-1])
        if row["route_mass_sq"] <= EPS:
            row["status"] = "no_mass"
            return original
        if ctx.fc_name == "fc1":
            w2 = self.downstream[ctx.block_id, ctx.expert_id].to(g)
            width, extra = divmod(g.size(1), w2.numel())
            if extra or width < 2:
                raise ValueError(f"Invalid FC1 shape for {key}")
            moment = fc1_diagonal(stats, w2, width - 1)
            outputs = None
        else:
            # The final hidden_width + 1 entries use the same layout as G1.
            if self.mode in FC1:
                hidden = self.downstream[ctx.block_id, ctx.expert_id].numel()
                stats = stats[-(hidden + 1):]
            outputs, extra = divmod(g.size(1), stats.numel())
            if extra or not outputs:
                raise ValueError(f"Invalid FC2 shape for {key}")
            moment = stats
        if moment.mean() <= EPS:
            row["status"] = "zero_metric"
            return original
        diag = regularize(moment, self.mode)
        old = self.previous_metric.get(key)
        if old is not None:
            diag = geodesic_metric(old, diag, RETENTION)
        row["metric_mean"] = float(diag.mean())

        def root(metric):
            return metric.sqrt() if outputs is None else expand_scale(metric, outputs)

        scale = root(diag)
        response = (original * scale).norm()
        row["response_before"] = float(response)
        if self.mode in ("A1", "A2"):
            if response <= EPS:
                row["status"] = "zero_response"
                return original
            d = original * (original.norm() / response)
        else:
            prev = ctx.previous_update
            if prev is not None:
                # E3 transports H by L_new^{-1} L_old before whitening.
                prev = prev * (scale if old is None else root(old))
                if old is not None and ctx.previous_update.norm() > EPS:
                    row["transport_cosine"] = float(torch.nn.functional.cosine_similarity(
                        ctx.previous_update, prev / scale, dim=0).clamp(-1, 1))
            df = self._solve_layer_group_update(g * scale, ctx.weights, prev) / scale
            row["functional_norm"] = float(df.norm())
            if row["functional_norm"] <= EPS:
                row["status"] = "zero_functional"
                return original
            d = original * (df.norm() / original.norm()) if self.mode == "S4" else df
            if self.mode == "E3":
                self.previous_metric[key] = diag.detach()
        row["response_after"] = float((d * scale).norm())
        return d


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--sensitivity_mode", choices=MODES, required=True)
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_sensitivity")
    cfg.sensitivity_mode = args.sensitivity_mode
    cfg.fixed_scale = FIXED.get(args.sensitivity_mode)
    cfg.metric_power = POWERS.get(args.sensitivity_mode, 1.0)
    cfg.metric_ridge = RIDGE
    cfg.metric_retention = RETENTION if args.sensitivity_mode == "E3" else None
    base.run_experiment(cfg, ExpertSensitivity)


if __name__ == "__main__":
    main()
