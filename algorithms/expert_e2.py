"""E2: independent FC spheres with route-weighted alignment and history."""
from dataclasses import replace
import math

from expert_manifold import ExpertManifold, main as run_manifold


class ExpertE2(ExpertManifold):
    route_stat = "route_mass"

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        cfg.collect_route_mass = self.route_stat == "route_mass"
        cfg.effective_expert_rho_mode = self.route_stat
        self.route_history = {}

    def summary_lines(self):
        return super().summary_lines() + [
            f"Effective expert alignment: {self.route_stat} | history: {self.route_stat} with decay"
        ]

    def _route_value(self, ctx, cid):
        stats = ctx.token_counts if self.requires_activation_counts else ctx.route_mass
        if stats is None:
            raise ValueError(f"Missing {self.route_stat} for {ctx.group_key}")
        return stats[cid][ctx.block_id][ctx.expert_id]

    def aggregate_expert(self, ctx):
        # Both the sphere and the bypass solver normalize after filtering
        # zero updates. Preserve the row order, including inactive clients.
        masses = [self._route_value(ctx, cid)
                  for cid in ctx.client_ids]
        if any(not math.isfinite(m) or m < 0 for m in masses):
            raise ValueError(f"Invalid {self.route_stat} for {ctx.group_key}")
        return super().aggregate_expert(
            replace(ctx, weights=ctx.client_updates.new_tensor(masses))
        )

    def _history_mass(self, ctx, bank):
        # Update even on bypass rounds. Match the timestamp of the last
        # nonzero direction and discard masses when their directions expire.
        previous = self.route_history.get(ctx.group_key, {})
        mass = {}
        for cid, timestamp in bank.last.items():
            if timestamp == self.round_id:
                value = self._route_value(ctx, cid)
                mass[cid] = value
            else:
                mass[cid] = previous[cid]
        self.route_history[ctx.group_key] = mass
        return mass


if __name__ == "__main__":
    run_manifold("expert_e2", ExpertE2)
