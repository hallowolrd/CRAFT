"""Additive entry point for clean_top2_diagnostics. Original files stay intact."""
import argparse
import csv
import math
import sys
from pathlib import Path
from contextlib import contextmanager
import torch
import base
from expert_craft import ExpertCRAFT


class CLSCounter:
    # Clients deep-copy the server model before training. Each copy starts empty.
    def __init__(self, module):
        self.enabled = False
        self.n = module.num_experts
        self.value = None

    def __call__(self, idx):
        if not self.enabled:
            return
        hits = torch.nn.functional.one_hot(idx[:, 0, :], self.n).sum((0, 1))
        self.value = hits if self.value is None else self.value + hits


def enable_cls(module, inputs):
    module.route_observer.enabled = module.training and module.collect_dispatch_counts


class Counts(dict):
    """Keep the native full-token mapping for original dispatch logging."""


@contextmanager
def capture_cls():
    # base.Clients calls this function once per local model. Scope the adapter
    # to the single-process experiment and restore it even on errors.
    original = base.collect_layer_token_counts
    def collect(model):
        counts = Counts(original(model))
        counter = model.blocks[5].ffn.route_observer
        if counter.value is not None and int(counter.value.sum()) != sum(counts[5]) // (model.pos_embed.shape[1]):
            raise ValueError("Inconsistent CLS count (check token layout)")
        counts.cls = counter.value.tolist() if counter.value is not None else [0]*counter.n
        return counts
    base.collect_layer_token_counts = collect
    try:
        yield
    finally:
        base.collect_layer_token_counts = original


def reliability(counts, mode):
    if mode == 'uniform':
        return torch.ones_like(counts)
    # Mean one over the usable clients. Cap high counts with a saturating
    # function. Use the same overall penalty scale as uniform.
    pos = counts[counts > 0]
    if not pos.numel():
        return torch.zeros_like(counts)
    raw = counts / (counts + pos.median())
    return raw / raw.mean()


def soft_update(U, rho, h, r, lam):
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError('lam must be positive and finite')
    s = r.sqrt()
    gram = U @ U.T
    system = s[:, None] * gram * s[None, :]
    system.diagonal().add_(lam)
    coeff = torch.linalg.solve(system, s * (rho - U @ h))
    return h + U.T @ (s * coeff)


class ReliableCRAFT(ExpertCRAFT):
    requires_activation_counts = True

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if self.expert_rho_mode != 'sample_count' or getattr(cfg, 'expert_diagnostics', False):
            raise ValueError('Use sample_count and disable expert_diagnostics')
        if len(model.blocks) != 6 or list(cfg.moe_layers) != [1,3,5]:
            raise ValueError('Expected 6 blocks with MoE at 1,3,5')
        self.round_id = 0
        self.rows = []
        if cfg.rel_mode == 'task':
            last = model.blocks[5].ffn
            if getattr(last, 'route_observer', None) is not None:
                raise ValueError('route_observer already occupied')
            last.route_observer = CLSCounter(last)
            last.register_forward_pre_hook(enable_cls)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        self.counts = res_clients['expert_token_counts']
        self.rows.clear()
        try:
            super().aggregate(server, res_clients)
            if getattr(self.cfg, 'dir_res', None):
                path = Path(self.cfg.dir_res) / 'reliability.csv'
                with path.open('a', newline='') as f:
                    w = csv.writer(f)
                    if f.tell() == 0:
                        w.writerow(['round','group','mode','lambda','usable','r_min','r_max','r_std','norm'])
                    w.writerows(self.rows)
            self.round_id += 1
        finally:
            self.counts = None


    def _stack_group_updates(self, group, client_state_by_id, current_state,
                             selected_client_ids, device):
        # Parent loops over expert groups sequentially and solves immediately.
        self.key = group['key']
        b,e = base.parse_expert_group_key(self.key)
        use_cls = self.cfg.rel_mode == 'task' and b == 5
        self.raw = [(self.counts[i].cls if use_cls else self.counts[i][b])[e]
                    for i in selected_client_ids]
        return super()._stack_group_updates(group, client_state_by_id, current_state,
                                            selected_client_ids, device)

    def _solve_layer_group_update(self, layer_client_updates, selected_client_weights,
                                  previous_layer_update, normalize_weights=True):
        g = layer_client_updates
        norms = torch.linalg.vector_norm(g, dim=1)
        mask = norms > 0
        U = g[mask]
        n = len(U)
        if n <= 1:
            d = U[0].clone() if n else g.new_zeros(g.size(1))
            stats = [None]*3
        else:
            U.div_(norms[mask,None])
            rho = self._normalize_client_weights(selected_client_weights[mask])
            h = self._normalized_reference_direction(previous_layer_update, g.size(1), g)
            r = reliability(g.new_tensor(self.raw)[mask], self.cfg.rel_mode)
            d = soft_update(U, rho, h, r, self.cfg.rel_lambda)
            stats = torch.stack([r.min(),r.max(),r.std(unbiased=False)]).tolist()
        norm = float(d.norm())
        if not math.isfinite(norm):
            raise FloatingPointError(self.key)
        self.rows.append([self.round_id,self.key,self.cfg.rel_mode,self.cfg.rel_lambda,n,*stats,norm])
        return d


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--rel_mode', choices=['uniform','all','task'], required=True)
    p.add_argument('--rel_lambda', type=float, default=0.1)
    args, sys.argv[1:] = p.parse_known_args()
    if not math.isfinite(args.rel_lambda) or args.rel_lambda <= 0:
        p.error('rel_lambda must be positive and finite')
    cfg = base.load_cfg(base.args_parser(), algorithm_name='expert_reliable')
    cfg.rel_mode, cfg.rel_lambda = args.rel_mode, args.rel_lambda
    if args.rel_mode == 'task':
        with capture_cls():
            base.run_experiment(cfg, ReliableCRAFT)
    else:
        base.run_experiment(cfg, ReliableCRAFT)


if __name__ == '__main__':
    main()
