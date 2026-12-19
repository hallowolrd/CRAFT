"""FC2-only geometry experiments. Run via run_geometry.py or --geometry_mode.

Each local model accumulates sum(a^2 [z,1]^2) over actual routed tokens.
The simulator passes these sums alongside each state dict, not as parameters.
Only a per-expert normalized diagonal is needed, so the common denominator
(token count) cancels. G6 uses no statistics.
"""
import argparse
import csv
from functools import partial
from pathlib import Path
import sys

import torch

import base
from expert_craft import ExpertCRAFT

MODES = ("G1", "G3", "G4", "G5", "G6")
RIDGE = 0.1
EPS = 1e-12


class RoutedMoments:
    """Deep-copied along with the client model. Hooks retain no autograd graph."""

    def __init__(self, layer):
        if getattr(layer, "route_observer", None) is not None:
            raise ValueError("MoE route observer already in use")
        self.total = self.probs = self.selected = None
        self.width = layer.experts[0].fc2.in_features
        layer.route_observer = self
        layer.router.register_forward_hook(self.router)
        for i, expert in enumerate(layer.experts):
            expert.fc2.register_forward_pre_hook(partial(self.capture, i))
        layer.register_forward_hook(self.release)

    @torch.no_grad()
    def router(self, module, inputs, logits):
        if module.training:
            self.probs = logits.float().softmax(-1).to(logits.dtype)
            if self.total is None:
                self.total = logits.new_zeros((logits.size(-1), self.width + 1),
                                              dtype=torch.float32)

    def __call__(self, selected):
        if self.probs is not None:
            self.selected = selected

    @torch.no_grad()
    def capture(self, i, module, inputs):
        if self.probs is None:
            return
        # Same row order as MoEFFN.forward's nonzero(as_tuple=True).
        mask = (self.selected == i).any(-1)
        a = self.probs[..., i][mask].float()
        z = inputs[0].float()
        self.total[i, :-1].add_((z * a[:, None]).square().sum(0))
        self.total[i, -1].add_(a.square().sum())

    def release(self, module, inputs, output):
        self.probs = self.selected = None


def attach_moments(model, state, prefix, metadata):
    if model.training and not prefix:
        state.fc2_moments = {
            i: block.ffn.route_observer.total for i, block in enumerate(model.blocks)
            if isinstance(block.ffn, base.MoEFFN)
        }


def metric_scale(moment, outputs, normalized=False):
    """Square root of the D1 diagonal in flat [weight, bias] order."""
    diag = moment / moment.mean().clamp_min(EPS) + RIDGE
    if normalized:
        diag = diag / (1 + RIDGE)
    scale = diag.sqrt()
    return torch.cat((scale[:-1].repeat(outputs), scale[-1].expand(outputs)))


class ExpertGeometry(ExpertCRAFT):
    supported_modes = MODES

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.mode = cfg.geometry_mode
        if self.mode not in self.supported_modes:
            raise ValueError(self.mode)
        if self.expert_rho_mode != "sample_count" or getattr(cfg, "expert_diagnostics", False):
            raise ValueError("Use sample_count and disable expert_diagnostics")
        self.moments = {}
        self.rows = []
        self.csv_fields = None
        if self.mode != "G6":
            for layer in model.moe_layers():
                RoutedMoments(layer)
            model.register_state_dict_post_hook(attach_moments)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows.clear()
        try:
            if self.mode != "G6":
                ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
                for cid in ids:
                    stats = getattr(res_clients["models"][cid], "fc2_moments", None)
                    if not stats or any(v is None for v in stats.values()):
                        raise ValueError(f"Missing routed FC2 statistics for client {cid}")
                    for block, sums in stats.items():
                        if block not in self.moments:
                            self.moments[block] = torch.zeros_like(sums)
                        self.moments[block].add_(sums)
            super().aggregate(server, res_clients)
        finally:
            self.moments.clear()
        if self.rows and getattr(self.cfg, "dir_res", None):
            with (Path(self.cfg.dir_res) / "geometry.csv").open("a", newline="") as f:
                # Optional R4 fields are populated in a different order after
                # round zero. Keep the original header for all later writes.
                if self.csv_fields is None:
                    self.csv_fields = tuple(self.rows[0])
                writer = csv.DictWriter(f, fieldnames=self.csv_fields)
                if not f.tell():
                    writer.writeheader()
                writer.writerows(self.rows)

    def aggregate_expert(self, ctx):
        if ctx.fc_name != "fc2":
            return super().aggregate_expert(ctx)
        g = ctx.client_updates
        norms = torch.linalg.vector_norm(g, dim=1)
        if not torch.isfinite(norms).all():
            raise FloatingPointError(ctx.group_key)
        active = norms > 0
        row = dict(round=ctx.round_id, group=ctx.group_key, mode=self.mode,
                   usable=int(active.sum()), status="ok", route_mass_sq=None,
                   current_norm=None, history_norm=None, baseline_norm=None,
                   functional_norm=None, cf_over_c=None, applied_over_c=None,
                   projection_drift=None, history_drift=None, norm=None)
        if row["usable"] < 2:
            row["status"] = "bypass"
            d = super().aggregate_expert(ctx)
            row["baseline_norm"] = float(d.norm())
        else:
            d = self.solve(ctx, norms, active, row)
        if not torch.isfinite(d).all():
            raise FloatingPointError(ctx.group_key)
        row["norm"] = float(d.norm())
        self.rows.append(row)
        return d

    def solve(self, ctx, norms, active, row):
        g = ctx.client_updates
        U = g[active] / norms[active, None]
        pinv = torch.linalg.pinv(U)
        rho = self._normalize_client_weights(ctx.weights[active])
        h = self._normalized_reference_direction(ctx.previous_update, g.size(1), g)

        def project(x):
            # Never form the parameter-by-parameter projector.
            return pinv @ (U @ x)

        c = pinv @ rho
        q = h - project(h)
        baseline = h + pinv @ (rho - U @ h)
        cn = c.norm()
        row.update(current_norm=float(cn), history_norm=float(q.norm()),
                   baseline_norm=float(baseline.norm()))
        if cn <= EPS:
            row["status"] = "zero_current"
            return baseline

        if self.mode == "G6":
            d = 0.85 * c + q
        else:
            moment = self.moments[ctx.block_id][ctx.expert_id].to(g)
            if not torch.isfinite(moment).all() or (moment < 0).any():
                raise FloatingPointError(ctx.group_key)
            row["route_mass_sq"] = float(moment[-1])
            if moment[-1] <= EPS:
                row["status"] = "no_mass"
                return baseline
            outputs, remainder = divmod(g.size(1), moment.numel())
            if remainder or not outputs:
                raise ValueError(f"Bad FC2 moment width for {ctx.group_key}")
            scale = metric_scale(moment, outputs, normalized=self.mode == "G5")
            if self.mode == "G5":
                magnitude = (c * scale).norm()
                if magnitude <= EPS:
                    row["status"] = "zero_response"
                    return baseline
                d = c * (cn / magnitude) + q
            else:
                prev = None if ctx.previous_update is None else ctx.previous_update * scale
                df = self._solve_layer_group_update(g * scale, ctx.weights, prev) / scale
                cf = project(df)
                fn = cf.norm()
                row.update(functional_norm=float(df.norm()), cf_over_c=float(fn / cn))
                if self.mode == "G1":
                    d = df
                elif self.mode == "G3":
                    d = cf + q
                elif fn <= EPS:
                    row["status"] = "zero_cf"
                    return baseline
                else:  # G4
                    d = cf * (cn / fn) + q

        applied = project(d)
        row.update(applied_over_c=float(applied.norm() / cn),
                   projection_drift=float((U @ (d - baseline)).norm()),
                   history_drift=float((d - applied - q).norm()))
        return d


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--geometry_mode", choices=MODES, required=True)
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_geometry")
    cfg.geometry_mode = args.geometry_mode
    base.run_experiment(cfg, ExpertGeometry)


if __name__ == "__main__":
    main()
