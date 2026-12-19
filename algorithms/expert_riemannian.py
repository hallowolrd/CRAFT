"""Controlled FC2 experiments on diagonal SPD metrics and the history sphere.

R1 transports history, R2 smooths the metric, R3 does both. Compare with G1.
R4 changes only the history direction at fixed CRAFT projections and norm.
G2 is the norm-matched G1 control. See README_riemannian.md.
"""
import argparse
import sys

import torch
import torch.nn.functional as F

import base
from expert_geometry import EPS, RIDGE, ExpertGeometry

MODES = ("R1", "R2", "R3", "R4", "G2")


def geodesic_metric(old, new, retention):
    """Diagonal affine-invariant interpolation, followed by trace matching."""
    mixed = (retention * old.log() + (1 - retention) * new.log()).exp()
    return mixed * (new.mean() / mixed.mean())


def expand_scale(diag, outputs):
    # Last coordinate is the homogeneous input for the FC2 bias.
    scale = diag.sqrt()
    return torch.cat((scale[:-1].repeat(outputs), scale[-1].expand(outputs)))


def sphere_history(U, metric, q, c, baseline, log):
    """Closest point to q on its sphere in ker(U) intersect ker(U M).

    Rows are rescaled to improve conditioning, without changing either kernel.
    Use the stacked system directly, never a square parameter-space matrix.
    """
    if q.norm() <= EPS:
        log["status"] = "no_history"
        return baseline
    V = F.normalize(U * metric, dim=1)
    log["functional_before"] = float((V @ q).norm())
    rows = torch.cat((U, V))
    z = q - torch.linalg.pinv(rows, rtol=1e-5) @ (rows @ q)
    if z.norm() <= 1e-5 * q.norm():
        log["status"] = "empty_intersection"
        return baseline
    z = z * (q.norm() / z.norm())
    candidate = c + z
    # The baseline pinv may have truncated singular directions. In that case
    # an exact joint null space need not preserve the original constraints.
    if ((U @ (candidate - baseline)).norm() > 1e-5 or (V @ z).norm() > 1e-5
            or not torch.isclose(candidate.norm(), baseline.norm(), atol=1e-7, rtol=1e-5)):
        log["status"] = "numerical_fallback"
        return baseline
    log["functional_after"] = float((V @ z).norm())
    log["retained_cosine"] = float(F.cosine_similarity(z, q, dim=0))
    return candidate


class ExpertRiemannian(ExpertGeometry):
    supported_modes = MODES

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.last_metric = {}
        self.retention = float(getattr(cfg, "metric_retention", .9))
        if not 0 <= self.retention < 1:
            raise ValueError("metric_retention must be in [0, 1)")

    def aggregate_expert(self, ctx):
        d = super().aggregate_expert(ctx)
        if ctx.fc_name == "fc2":
            row = self.rows[-1]
            if row["status"] != "ok":
                # A bypass writes a fresh update in base.py. Never pair that
                # update with an older scale when the group becomes active.
                self.last_metric.pop(ctx.group_key, None)
            for name in ("raw_log_change", "used_log_change", "transport_cosine",
                         "functional_before", "functional_after", "retained_cosine"):
                row.setdefault(name, None)
            row["norm_error"] = abs(row["norm"] - row["baseline_norm"])
        return d

    def solve(self, ctx, norms, active, row):
        g = ctx.client_updates
        key = ctx.group_key
        moment = self.moments[ctx.block_id][ctx.expert_id].to(g)
        if not torch.isfinite(moment).all() or (moment < 0).any():
            raise FloatingPointError(key)
        outputs, remainder = divmod(g.size(1), moment.numel())
        if remainder or not outputs:
            raise ValueError(f"Bad FC2 moment width for {key}")
        U = g[active] / norms[active, None]
        pinv = torch.linalg.pinv(U)
        rho = self._normalize_client_weights(ctx.weights[active])
        h = self._normalized_reference_direction(ctx.previous_update, g.size(1), g)
        c = pinv @ rho
        q = h - pinv @ (U @ h)
        baseline = h + pinv @ (rho - U @ h)
        row.update(route_mass_sq=float(moment[-1]), current_norm=float(c.norm()),
                   history_norm=float(q.norm()), baseline_norm=float(baseline.norm()))
        if moment[-1] <= EPS or c.norm() <= EPS:
            row["status"] = "no_mass" if moment[-1] <= EPS else "zero_current"
            return baseline

        raw = moment / moment.mean().clamp_min(EPS) + RIDGE
        old = self.last_metric.get(key)
        diag = raw
        if old is not None:
            if self.mode in ("R2", "R3"):
                diag = geodesic_metric(old, raw, self.retention)
            row["raw_log_change"] = float((raw.log() - old.log()).square().mean().sqrt())
            row["used_log_change"] = float((diag.log() - old.log()).square().mean().sqrt())
        self.last_metric[key] = diag.detach()
        scale = expand_scale(diag, outputs)

        if self.mode == "R4":
            d = sphere_history(U, scale.square(), q, c, baseline, row)
        else:
            prev = ctx.previous_update
            if prev is not None:
                if old is not None and self.mode in ("R1", "R3"):
                    # T = L_new^{-1} L_old. The solver needs L_new T prev,
                    # so pass L_old prev directly and avoid a round trip.
                    transformed = prev * expand_scale(old, outputs)
                    if prev.norm() > EPS:
                        row["transport_cosine"] = float(F.cosine_similarity(
                            prev, transformed / scale, dim=0))
                    prev = transformed
                else:
                    prev = prev * scale
            df = self._solve_layer_group_update(g * scale, ctx.weights, prev) / scale
            row.update(functional_norm=float(df.norm()),
                       cf_over_c=float((pinv @ (U @ df)).norm() / c.norm()))
            if self.mode == "G2":
                if df.norm() <= EPS:
                    row["status"] = "zero_functional"
                    return baseline
                d = df * (baseline.norm() / df.norm())
            else:
                d = df
        applied = pinv @ (U @ d)
        row.update(applied_over_c=float(applied.norm() / c.norm()),
                   projection_drift=float((U @ (d - baseline)).norm()),
                   history_drift=float((d - applied - q).norm()))
        return d


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--geometry_mode", choices=MODES, required=True)
    parser.add_argument("--metric_retention", type=float, default=.9)
    args, sys.argv[1:] = parser.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_riemannian")
    cfg.update(vars(args))
    base.run_experiment(cfg, ExpertRiemannian)


if __name__ == "__main__":
    main()
