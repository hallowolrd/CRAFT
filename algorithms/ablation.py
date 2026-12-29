"""HERA ablations for CRAFT/acg. Run from the repository root.

    python algorithms/ablation.py --list
    python algorithms/ablation.py --variant E04 --dry-run
    python algorithms/ablation.py --variant E19 --seed 77

E01..E18 are row-major (current alignment x history). E18 is full HERA.
E19..E21 use the same history and gradient as E18, changing geometry only.
E22 removes age decay, not the history window. Each invocation runs one case.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

import torch
from omegaconf import OmegaConf

import base
from expert_manifold import ALGORITHM_NAME, EPS, TOL, ExpertManifold


@dataclass(frozen=True)
class Variant:
    alignment: str
    history: str
    solver: str


ALIGNMENTS = ("uniform", "sample", "count", "routing", "gradient", "task")
HISTORIES = ("off", "age", "task_age")
CASES = {
    f"E{3*i+j+1:02d}": Variant(a, h, "none" if h == "off" else "sphere")
    for i, a in enumerate(ALIGNMENTS)
    for j, h in enumerate(HISTORIES)
}
CASES.update(
    E19=Variant("task", "task_age", "euclidean"),
    E20=Variant("task", "task_age", "euclidean_norm"),
    E21=Variant("task", "task_age", "null"),
    E22=Variant("task", "task", "sphere"),
)


class ExtraStatistic:
    """Read detached dispatch data on the local copy, never on the server model.

    The native gradient_route_mass stays intact, including in E12 and E15.
    The additional O(experts) statistic is keyed by the actual client id.
    """

    def __init__(self, kind):
        self.kind = kind
        self.by_client = {}

    def prepare_round(self, model_server):
        self.by_client.clear()

    def begin_client(self, model):
        self.totals = {}
        self.handles = []
        for index, block in enumerate(model.blocks):
            layer = block.ffn
            if not isinstance(layer, base.MoEFFN):
                continue
            if layer.route_observer is not None:
                raise RuntimeError("MoE route observer already in use")
            buf = torch.zeros(layer.num_experts, device=next(layer.parameters()).device)
            self.totals[index] = buf
            if self.kind == "routing":
                def observe(ids, gates, buf=buf):
                    buf.scatter_add_(0, ids.reshape(-1), gates.detach().float().reshape(-1))
                layer.route_observer = observe
            else:
                # MoEFFN emits packed valid tokens. Use its actual Top-k decisions.
                def remember(ids, gates, layer=layer):
                    layer._ablation_ids = ids.detach()
                layer.route_observer = remember
                self.handles.append(layer.register_forward_hook(self._output_hook(buf)))

    @staticmethod
    def _output_hook(buf):
        def on_output(layer, inputs, out):
            ids = layer._ablation_ids
            del layer._ablation_ids
            batch = layer.route_batch_size

            def collect(grad):
                if not layer.skip_route_gradient:
                    # Match E7's task-only batch-mean correction, omitting p(e|x).
                    strength = grad.detach().float().norm(dim=-1) * batch
                    buf.scatter_add_(0, ids.reshape(-1),
                                     strength.unsqueeze(-1).expand_as(ids).reshape(-1))
            if out.requires_grad:
                out.register_hook(collect)
        return on_output

    def begin_batch(self, data, labels):
        pass

    def penalty(self, model, model_server):
        return 0.0  # base.Clients calls this for every local policy.

    def finish_client(self, model, client_id, res_clients):
        for handle in self.handles:
            handle.remove()
        for layer in model.moe_layers():
            layer.route_observer = None
        self.by_client[client_id] = {i: mass.tolist() for i, mass in self.totals.items()}
        self.totals.clear()


def geometry_step(sphere, history, weights, cap, solver):
    """E19..E21: use six trial budgets matched to E18's sphere chord lengths.

    At trial k use length 2*r*sin((cap/2**k)/2). E20 restores the norm
    after the trial. Reject non-decreasing loss just like the E7 line search.
    The second return value is the accepted backtrack index, not an angle.
    """
    d = sphere.d
    scores = history @ d

    def loss(values):
        return float(weights @ values.clamp_max(0).square())

    before = loss(scores)
    direction = (weights * (-scores).clamp_min(0)) @ history
    if solver == "null":
        direction = sphere.null(direction)
    elif solver not in ("euclidean", "euclidean_norm"):
        raise ValueError(solver)
    size = float(direction.norm())
    if size <= EPS:
        return d, None, "zero_direction", before, before
    unit = direction / size
    for k in range(6):
        length = 2 * sphere.radius * math.sin(cap / (2 ** (k + 1)))
        trial = d + length * unit
        if solver == "euclidean_norm":
            n = trial.norm()
            if float(n) <= EPS:
                continue
            trial = trial * (d.norm() / n)
        after = loss(history @ trial)
        if not math.isfinite(after) or after >= before:
            continue
        if solver == "null" and sphere.errors(trial)[0] > TOL:
            continue
        if solver == "euclidean_norm" and sphere.errors(trial)[1] > TOL:
            continue
        return trial, k, "ok", before, after
    return d, None, "no_descent", before, before


class Ablation(ExpertManifold):
    def __init__(self, cfg, model):
        self.code = cfg.variant
        self.case = CASES[self.code]
        self.requires_activation_counts = self.case.alignment == "count"
        super().__init__(cfg, model)
        cfg.ablation = self.code
        cfg.effective_expert_rho_mode = self.case.alignment
        self.local_policy = (ExtraStatistic(self.case.alignment)
                             if self.case.alignment in ("routing", "gradient") else None)

    def summary_lines(self):
        return base.ExpertAggregator.summary_lines(self) + [f"{self.code}: {self.case}"]

    def _current_weights(self, ctx):
        mode = self.case.alignment
        if mode == "sample":
            return ctx.weights
        if mode == "uniform":
            return torch.ones_like(ctx.weights)
        if mode == "count":
            src = ctx.token_counts
        elif mode in ("routing", "gradient"):
            src = self.local_policy.by_client
        else:
            src = ctx.route_mass
        if src is None:
            raise RuntimeError(f"{self.code} missing {mode} statistics")
        values = [src[i][ctx.block_id][ctx.expert_id] for i in ctx.client_ids]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise FloatingPointError(f"Invalid {mode} weights: {ctx.group_key}")
        return ctx.client_updates.new_tensor(values)

    def aggregate_expert(self, ctx):
        # Preserve the original E7 path for both the reference and no-decay run.
        if self.code in ("E18", "E22"):
            return super().aggregate_expert(ctx)
        key = ctx.group_key
        sphere, d, row = self._start(key, ctx.client_updates,
                                     self._current_weights(ctx), ctx.client_ids)
        bank = self.banks[key]
        row["requested_angle"] = self.cap
        mass = None
        if self.case.history == "age":
            mass = dict.fromkeys(bank.last, 1.0)
        elif self.case.history == "task_age":
            # Keep this updated even on bypass/no-history rounds. Never substitute
            # the current alignment statistic for the cached task contribution.
            mass = self._history_mass(ctx, bank)
        if mass is not None and row["status"] == "ok":
            ids, weights, age = self._absent(bank.last, ctx.client_ids, d, mass)
            row.update(cached=len(ids), history_age=age)
            if not ids:
                row["status"] = "no_cache"
            else:
                history = torch.nn.functional.normalize(bank.read(ids, d), dim=1)
                if self.case.solver == "sphere":
                    d, angle, status, before, after = self._step(sphere, history, weights, row)
                    row["rotation_angle"] = angle
                    k = round(math.log2(self.cap / angle)) if angle > 0 else None
                else:
                    d, k, status, before, after = geometry_step(
                        sphere, history, weights, self.cap, self.case.solver)
                row.update(status=status, conflict_before=before, conflict_after=after,
                           backtracking_steps=5 if status == "no_descent" else k)
        return self._finish(sphere, d, row)

    def _finish(self, sphere, d, row):
        row.update(mode=self.code, alignment=self.case.alignment,
                   history_mode=self.case.history, solver=self.case.solver)
        if self.case.solver in ("euclidean", "euclidean_norm", "null"):
            # These are straight steps, not rotations. Compare step_distance.
            row["rotation_angle"] = None
        return super()._finish(sphere, d, row)


def parse_config(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="Other training flags are passed to base.args_parser.")
    parser.add_argument("--variant", "--ablation", type=str.upper, choices=CASES)
    parser.add_argument("--list", action="store_true", help="List variants and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit")
    opt, rest = parser.parse_known_args(argv)
    if opt.list:
        for key, case in CASES.items():
            print(f"{key}  {case.alignment:9} {case.history:9} {case.solver}")
        return None
    if not opt.variant:
        parser.error("Specify --variant E01 ... E22, or --list")
    case = CASES[opt.variant]
    # base.args_parser reads sys.argv. Restore it even on parser failures.
    old = sys.argv
    try:
        sys.argv = [old[0], *rest]
        args = base.args_parser(ALGORITHM_NAME)
    finally:
        sys.argv = old
    user = OmegaConf.load(args.cfg) if args.cfg else {}
    defaults = dict(dataset="subj", server_lr=0.5, shared_server_lr=1.0,
                    history_window=10, memory_decay=0.95, max_angle=0.9,
                    output_dir="outputs/ablation", run_name=opt.variant)
    for key, value in defaults.items():
        if getattr(args, key, None) is None and key not in user:
            setattr(args, key, value)
    cfg = base.load_cfg(args, ALGORITHM_NAME)
    if case.history == "off":
        cfg.max_angle = 0.0
    elif not (0 < cfg.max_angle <= math.pi / 2):
        parser.error("History-enabled variants require 0 < max_angle <= pi/2")
    if opt.variant == "E22":
        cfg.memory_decay = 1.0
    if cfg.expert_rho_mode != "sample_count":
        parser.error("Use --variant for alignment and leave expert_rho_mode at sample_count")
    cfg.alg = "ablation_" + opt.variant.lower()
    cfg.variant = opt.variant
    cfg.alignment = case.alignment
    cfg.history_mode = case.history
    cfg.solver = case.solver
    if opt.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return None
    return cfg


def main():
    cfg = parse_config()
    if cfg is not None:
        base.run_experiment(cfg, Ablation)


if __name__ == "__main__":
    main()
