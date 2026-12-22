"""Controlled FC-level ablations of E2. See README for the experimental design."""
import argparse
import math
import sys

import torch
from torch.nn import functional as F

import base
from expert_e2 import ExpertE2
from expert_manifold import EPS, Sphere, independent_step, main as run_manifold

VARIANTS = tuple(f"e{i}" for i in range(5, 14)) + ("b0", "b1", "b2")
BANK_REFERENCE = {"e8", "e9", "e10"}
DRIFT = {"e12", "e13"}


def jsd(a, b):
    """Natural-log JSD between co-expert counts. Missing evidence is neutral."""
    if not a.sum() or not b.sum():
        return 0.
    p, q = a.double() / a.sum(), b.double() / b.sum()
    mid = .5 * (p + q)
    def kl(x):
        valid = x > 0
        return (x[valid] * (x[valid].log() - mid[valid].log())).sum()
    return max(0., float(.5 * (kl(p) + kl(q))))


class ExpertAblation(ExpertE2):
    def __init__(self, cfg, model):
        self.variant = cfg.ablation
        if self.variant not in VARIANTS:
            raise ValueError(self.variant)
        if self.variant == "e5":
            self.route_stat = "activation_count"
            self.requires_activation_counts = True
        super().__init__(cfg, model)
        cfg.route_mode = {"e6": "cls", "e7": "gradient"}.get(self.variant, "all")
        if cfg.route_mode != "all":
            cfg.effective_expert_rho_mode = cfg.route_mode + "_route_mass"
        if self.variant in {"e11", "e12"}:
            cfg.memory_decay = self.decay = 1.
        if self.variant in {"b0", "e10"}:
            cfg.max_angle = self.cap = 0.
        cfg.collect_route_pairs = self.variant in DRIFT
        if cfg.collect_route_pairs:
            if any(layer.top_k != 2 for layer in model.moe_layers()):
                raise ValueError("E12/E13 require Top-2 routing")
            self.beta = float(cfg.drift_beta)
            if not math.isfinite(self.beta) or self.beta < 0:
                raise ValueError("drift_beta must be finite and nonnegative")
            self.pairs = {}

    def aggregate(self, server, res_clients):
        if self.variant in DRIFT:
            uploads = res_clients["expert_pairs"]
            t = self.round_id
            self.pairs[t] = {
                block: sum(client[block] for client in uploads.values())
                for block in next(iter(uploads.values()))
            }
            self.pairs.pop(t - self.window - 1, None)
            self.drift = {}
        super().aggregate(server, res_clients)
        if self.variant in BANK_REFERENCE:
            self.previous_expert_updates.clear()

    def _history_mass(self, ctx, bank):
        mass = super()._history_mass(ctx, bank)
        if self.variant not in DRIFT:
            return mass
        t, block, expert = self.round_id, ctx.block_id, ctx.expert_id
        adjusted = {}
        for cid, old in bank.last.items():
            key = (block, expert, old)
            if key not in self.drift:
                self.drift[key] = jsd(self.pairs[t][block][expert], self.pairs[old][block][expert])
            # Never compound drift penalties in the persistent mass cache.
            adjusted[cid] = mass[cid] * math.exp(-self.beta * self.drift[key])
        return adjusted

    def _make_sphere(self, key, U, rho, ids, prev):
        if self.variant not in BANK_REFERENCE:
            return super()._make_sphere(key, U, rho, ids, prev)
        bank = self.banks[key]
        # Current clients have just been recorded. Only absent rows can be read,
        # so their previous masses are still valid before _history_mass runs.
        absent, weights, _ = self._absent(bank.last, ids, U, self.route_history.get(key, {}))
        zero = U.new_zeros(U.size(1))
        if not absent:
            return Sphere(U, rho, zero)
        history = F.normalize(bank.read(absent, U), dim=1)
        if self.variant == "e9":
            p = torch.linalg.pinv(U) @ rho
            weights = weights * (-(history @ p)).clamp_min(0)
        ref = weights @ history
        length = ref.norm()
        return Sphere(U, rho, ref / length if length > EPS else zero)

    def _step(self, sphere, history, weights, row):
        if self.variant not in {"b1", "b2"}:
            return super()._step(sphere, history, weights, row)
        # Match E2's accepted chord length at this exact state, including skips.
        target, angle, status, before, _ = independent_step(sphere, history, weights, self.cap)
        d = sphere.d
        distance = (target - d).norm()
        row.update(match_angle=angle, match_distance=float(distance))
        if not angle:
            return d, 0., status, before, before
        descent = (weights * (-(history @ d)).clamp_min(0)) @ history
        if self.variant == "b2":
            # Use the numerical row space even if E2's default pinv truncates it.
            descent = descent - torch.linalg.pinv(sphere.U, rtol=1e-6) @ (sphere.U @ descent)
        length = descent.norm()
        if length <= EPS:
            return d, 0., "zero_direction", before, before
        candidate = d + distance * (descent / length)
        after = float(weights @ (history @ candidate).clamp_max(0).square())
        return candidate, 0., "matched", before, after

    def _finish(self, sphere, d, row):
        row["mode"] = self.variant.upper()
        row.setdefault("match_angle", None)
        row.setdefault("match_distance", None)
        row["step_distance"] = float((d - sphere.d).norm()) if sphere else 0.
        return super()._finish(sphere, d, row)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--variant", required=True, type=str.lower, choices=VARIANTS)
    parser.add_argument("--drift_beta", type=float, default=None)
    args, sys.argv[1:] = parser.parse_known_args()
    if args.drift_beta is not None and args.variant not in DRIFT:
        parser.error("--drift_beta only applies to E12/E13")

    def build(cfg, model):
        cfg.ablation = args.variant
        if args.variant in DRIFT:
            cfg.drift_beta = 1. if args.drift_beta is None else args.drift_beta
        return ExpertAblation(cfg, model)

    run_manifold("expert_" + args.variant, build)


if __name__ == "__main__":
    main()
