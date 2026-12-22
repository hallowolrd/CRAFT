"""E2: independent FC spheres with route-weighted expert history."""
import math

from expert_manifold import ExpertManifold, main as run_manifold


class ExpertE2(ExpertManifold):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        cfg.collect_route_mass = True
        self.route_history = {}

    def _history_mass(self, ctx, bank):
        # Update even on bypass rounds. Match the timestamp of the last
        # nonzero direction and discard masses when their directions expire.
        previous = self.route_history.get(ctx.group_key, {})
        mass = {}
        for cid, timestamp in bank.last.items():
            if timestamp == self.round_id:
                value = ctx.route_mass[cid][ctx.block_id][ctx.expert_id]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid route mass for {ctx.group_key}, client {cid}")
                mass[cid] = value
            else:
                mass[cid] = previous[cid]
        self.route_history[ctx.group_key] = mass
        return mass


if __name__ == "__main__":
    run_manifold("expert_e2", ExpertE2)
