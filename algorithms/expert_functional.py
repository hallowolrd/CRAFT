"""Route-weighted CRAFT targets. These are proxies, not measured loss changes.

--route_stat count/mass/squared sums 1, selected gate probability, or its
square. --route_scope task uses CLS only in the last transformer block;
all uses all tokens throughout. The in-process simulator carries one scalar
per client/expert on the uploaded state dict, outside model parameter keys.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
import base


class RouteObserver:
    """Each client's deep copy starts with an empty accumulator."""

    def __init__(self, stat, cls_only):
        self.stat = stat
        self.cls_only = cls_only
        self.total = None
        self.logits = None

    def observe_logits(self, router, inputs, output):
        self.logits = output.detach() if router.training else None

    @torch.no_grad()
    def __call__(self, selected):
        logits, self.logits = self.logits, None
        if logits is None:
            return
        if self.cls_only:
            logits, selected = logits[:, :1], selected[:, :1]
        # Use the actual selected indices and the model's unrenormalized
        # softmax weights. No gradient or routing change.
        mask = torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, selected, 1.)
        if self.stat != "count":
            probs = logits.float().softmax(-1).to(logits.dtype).float()
            mask.mul_(probs if self.stat == "mass" else probs.square())
        sums = mask.sum((0, 1))
        self.total = sums if self.total is None else self.total + sums


def attach_scores(model, state, prefix, metadata):
    """Client.state_dict() is passed directly to aggregation by base.Clients."""
    if not prefix and model.training:
        state.route_scores = {
            b: block.ffn.route_observer.total
            for b, block in enumerate(model.blocks)
            if isinstance(block.ffn, base.MoEFFN)
        }


class ExpertFunctional(base.ExpertAggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if self.expert_rho_mode != "sample_count" or getattr(cfg, "expert_diagnostics", False):
            raise ValueError("Use sample_count without expert_diagnostics")
        for b, block in enumerate(model.blocks):
            layer = block.ffn
            if not isinstance(layer, base.MoEFFN):
                continue
            if getattr(layer, "route_observer", None) is not None:
                raise ValueError("MoE observer already occupied")
            last_cls = cfg.route_scope == "task" and b == len(model.blocks) - 1
            layer.route_observer = RouteObserver(cfg.route_stat, last_cls)
            layer.router.register_forward_hook(layer.route_observer.observe_logits)
        model.register_state_dict_post_hook(attach_scores)

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        self.rows = []
        self.scores = {}
        for i in ids:
            scores = getattr(res_clients["models"][i], "route_scores", None)
            if scores is None or any(x is None for x in scores.values()):
                raise ValueError(f"Missing route statistics for client {i}")
            self.scores[i] = scores
        try:
            super().aggregate(server, res_clients)
        finally:
            self.scores.clear()
        if getattr(self.cfg, "dir_res", None):
            with (Path(self.cfg.dir_res) / "functional.csv").open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.rows[0].keys())
                if not f.tell():
                    w.writeheader()
                w.writerows(self.rows)

    def aggregate_expert(self, ctx):
        g = ctx.client_updates
        raw = torch.stack([self.scores[i][ctx.block_id][ctx.expert_id]
                           for i in ctx.client_ids]).to(g)
        if not torch.isfinite(raw).all():
            raise FloatingPointError(ctx.group_key)
        mask = torch.linalg.vector_norm(g, dim=1) > 0
        mass = float(raw[mask].sum())
        weights = ctx.weights if mass == 0 else self._normalize_client_weights(raw)
        d = self._solve_layer_group_update(g, weights, ctx.previous_update)
        if not torch.isfinite(d).all():
            raise FloatingPointError(ctx.group_key)
        self.rows.append(dict(round=ctx.round_id, group=ctx.group_key, usable=int(mask.sum()),
                              active_mass=mass, fallback=int(mass == 0), norm=float(d.norm())))
        return d


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--route_stat", choices=["count", "mass", "squared"], default="mass")
    p.add_argument("--route_scope", choices=["all", "task"], default="task")
    args, sys.argv[1:] = p.parse_known_args()
    cfg = base.load_cfg(base.args_parser(), algorithm_name="expert_functional")
    cfg.update(vars(args))
    base.run_experiment(cfg, ExpertFunctional)


if __name__ == "__main__":
    main()
