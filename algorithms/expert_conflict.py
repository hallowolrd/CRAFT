"""Conflict-aware consensus projection for clean_top2_diagnostics."""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import base

MODES = ('original', 'soft', 'fixed', 'adaptive_ref', 'full')


def project(g, p, h, mode, tau, original=None):
    """p is normalized sample mass. original is the unmodified baseline result."""
    if mode not in MODES or tau <= 0:
        raise ValueError((mode, tau))
    norms = torch.linalg.norm(g, 2, 1)
    U = g / norms[:, None]
    gram = U @ U.T
    pairs = torch.triu(p[:, None] * p[None, :], 1)
    mass = pairs.sum()
    negative = torch.clip(-gram, 0., 1.)
    C = (pairs * negative).sum() / torch.clip(mass, 1e-30, None)
    a = p @ g
    size = torch.linalg.norm(a)
    scale = p @ norms
    valid = size > 1e-6 * scale
    consensus = torch.where(valid, a / torch.clip(size, 1e-30, None), h)
    gate = C / (C + tau)
    alpha = {'soft': 1., 'fixed': .5}.get(mode, gate)
    mu = 1. + 18. * gate if mode == 'full' else 10.
    if mode == 'original':
        if original is None:
            raise ValueError('missing baseline')
        d = original
        alpha, mu = 1., None
    else:
        v = (1. - alpha) * consensus + alpha * h
        lhs = gram.clone()

        lhs.diagonal().add_(1. / mu)
        d = v + U.T @ torch.linalg.solve(lhs, p - U @ v)
    length = torch.linalg.norm(d)
    cosine = (a @ d) / torch.clip(size * length, 1e-30, None)
    stats = dict(C=C, A=1.-size/scale, neg_fraction=(pairs*(gram < 0)).sum()/torch.clip(mass,1e-30,None),
                 gate=gate, alpha=alpha, mu=mu, norm=length,
                 cos_avg=torch.clip(cosine,-1.,1.) if valid and length > 0 else None,
                 residual=torch.linalg.norm(U @ d - p))
    return d, stats


class ConflictCRAFT(base.ExpertAggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if self.expert_rho_mode != 'sample_count' or getattr(cfg, 'expert_diagnostics', False):
            raise ValueError('Use sample_count without expert_diagnostics')
        self.rows = []

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.rows.clear()
        super().aggregate(server, res_clients)
        if len(self.rows) != len(self.expert_group_ids):
            raise RuntimeError('Unexpected group count')
        if getattr(self.cfg, 'dir_res', None):
            path = Path(self.cfg.dir_res) / 'conflict.csv'
            with path.open('a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=['round','group','mode','usable','C','A',
                    'neg_fraction','gate','alpha','mu','norm','cos_avg','residual','full_cos_same','full_norm_same'])
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(self.rows)

    def aggregate_expert(self, ctx):
        if not ctx.normalize_weights:
            raise ValueError('Normalized sample weights required')
        g = ctx.client_updates
        selected_client_weights = ctx.weights
        previous_layer_update = ctx.previous_update
        norms = torch.linalg.vector_norm(g, dim=1)
        if not torch.isfinite(norms).all():
            raise FloatingPointError(ctx.group_key)
        mask = norms > 0
        n = int(mask.sum())
        mode = self.cfg.conflict_mode
        d = None
        if n < 2 or mode == 'original':
            d = super()._solve_layer_group_update(g, selected_client_weights, previous_layer_update)
        if n >= 2:
            p = self._normalize_client_weights(selected_client_weights[mask])
            h = self._normalized_reference_direction(previous_layer_update, g.size(1), g)
            usable = g[mask]
            d, stats = project(usable, p, h, mode, self.cfg.conflict_tau, d)
            # Replay the proposal without changing baseline weights or history.
            if mode == 'original':
                _, alt = project(usable, p, h, 'full', self.cfg.conflict_tau)
                stats.update(full_cos_same=alt['cos_avg'], full_norm_same=alt['norm'])
        else:
            stats = dict(norm=d.norm())
        values = {k:float(v) for k,v in stats.items() if v is not None}
        if not all(map(math.isfinite, values.values())):
            raise FloatingPointError(ctx.group_key)
        self.rows.append(dict(round=ctx.round_id, group=ctx.group_key, mode=mode, usable=n, **values))
        return d


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--conflict_mode', choices=MODES, required=True)
    parser.add_argument('--conflict_tau', type=float, default=.01)
    args, sys.argv[1:] = parser.parse_known_args()
    if not math.isfinite(args.conflict_tau) or args.conflict_tau <= 0:
        parser.error('tau must be positive and finite')
    cfg = base.load_cfg(base.args_parser(), algorithm_name='expert_conflict')
    cfg.conflict_mode = args.conflict_mode
    cfg.conflict_tau = args.conflict_tau
    base.run_experiment(cfg, ConflictCRAFT)
