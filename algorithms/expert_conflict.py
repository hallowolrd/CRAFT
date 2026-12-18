"""Conflict-aware consensus projection for clean_top2_diagnostics."""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import base
from expert_craft import ExpertCRAFT
from conflict_core import MODES, project


class ConflictCRAFT(ExpertCRAFT):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if self.expert_rho_mode != 'sample_count' or getattr(cfg, 'expert_diagnostics', False):
            raise ValueError('Use sample_count without expert_diagnostics')
        self.tick = 0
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
        self.tick += 1

    def _stack_group_updates(self, group, *args, **kwargs):
        self.key = group['key']
        return super()._stack_group_updates(group, *args, **kwargs)

    def _solve_layer_group_update(self, layer_client_updates, selected_client_weights,
                                  previous_layer_update, normalize_weights=True):
        if not normalize_weights:
            raise ValueError('Normalized sample weights required')
        g = layer_client_updates
        norms = torch.linalg.vector_norm(g, dim=1)
        if not torch.isfinite(norms).all():
            raise FloatingPointError(self.key)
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
            raise FloatingPointError(self.key)
        self.rows.append(dict(round=self.tick, group=self.key, mode=mode, usable=n, **values))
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
