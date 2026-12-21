"""Within-expert joint CRAFT aggregation (experiment B) for SwitchViT MoE.

Same protocol as ``expert_craft``:

  * every non-expert tensor (router, attention, dense FFN, LayerNorm, patch
    embedding, CLS token, position embedding, classifier) is aggregated by
    sample-count weighted FedAvg with server step ``shared_server_lr``;
  * the 12 expert FFNs (MoE blocks 2/4/6 x 4 experts) are aggregated by the
    original CRAFT solver with rho source ``expert_rho_mode`` and step
    ``server_lr``.

The only difference to ``expert_craft`` is the CRAFT grouping of expert
parameters.  Instead of one CRAFT group per linear layer (``fc1`` and ``fc2``
solved separately -> 24 groups), all parameters of one expert FFN are
concatenated into a single joint update vector

    [fc1.weight, fc1.bias, fc2.weight, fc2.bias]

and projected together as one group (3 blocks x 4 experts = 12 CRAFT groups,
131,712 parameters each at dim=128).  This tests whether resolving conflicts
for the expert *as a whole function* beats resolving them per linear layer.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import List

import base

ALGORITHM_NAME = "expert_joint_craft"


class ExpertJointCRAFT(base.ExpertAggregator):
    """CRAFT on 12 joint expert-FFN groups, sample-weighted FedAvg elsewhere."""

    def aggregate_expert(self, ctx):
        return self._solve_layer_group_update(
            ctx.client_updates, ctx.weights, ctx.previous_update, ctx.normalize_weights
        )

    def _build_groups(self) -> None:
        """Build the standard layer groups, then merge fc1+fc2 per expert."""
        super()._build_groups()
        self._merge_expert_groups_within_expert()

    def _merge_expert_groups_within_expert(self) -> None:
        """Join each expert's fc1 and fc2 groups into one contiguous group."""
        merged = OrderedDict()
        for group in self.groups:
            if not group["is_expert"]:
                merged[("shared", group["key"])] = group
                continue
            block_index, expert_index = base.parse_expert_group_key(group["key"])
            join_key = ("expert", block_index, expert_index)
            if join_key not in merged:
                # Reuse the first sub-group's key (``...experts.<e>.fc1``):
                # parse_expert_group_key still yields the right (block, expert),
                # so activation-count rho modes keep working unchanged.
                merged[join_key] = {
                    "key": group["key"],
                    "names": list(group["names"]),
                    "specs": list(group["specs"]),
                    "slice": group["slice"],
                    "numel": int(group["numel"]),
                    "is_expert": True,
                }
            else:
                target = merged[join_key]
                if target["slice"].stop != group["slice"].start:
                    raise ValueError(
                        f"Expert groups for {join_key} are not adjacent in state order."
                    )
                target["slice"] = slice(target["slice"].start, group["slice"].stop)
                target["names"].extend(group["names"])
                target["specs"].extend(group["specs"])
                target["numel"] += int(group["numel"])

        self.groups: List[dict] = list(merged.values())
        self.layer_group_slices = [g["slice"] for g in self.groups]

        self.expert_group_ids = [i for i, g in enumerate(self.groups) if g["is_expert"]]
        self.shared_group_ids = [i for i, g in enumerate(self.groups) if not g["is_expert"]]

        self.expert_names = set()
        for group_id in self.expert_group_ids:
            self.expert_names.update(self.groups[group_id]["names"])

        self.expert_specs = []
        self.expert_group_sub_slices = []
        cursor = 0
        for group_id in self.expert_group_ids:
            self.expert_specs.extend(self.groups[group_id]["specs"])
            width = self.groups[group_id]["numel"]
            self.expert_group_sub_slices.append((group_id, slice(cursor, cursor + width)))
            cursor += width
        self.expert_flat_size = cursor

        total = sum(g["numel"] for g in self.groups)
        expert_total = sum(self.groups[i]["numel"] for i in self.expert_group_ids)
        if total != self.total_numel:
            raise ValueError("Joint expert groups do not cover the full flattened state.")
        if expert_total != self.expert_numel:
            raise ValueError("Joint expert group widths are inconsistent.")
        self.total_numel = total
        self.expert_numel = expert_total

    def summary_lines(self) -> List[str]:
        lines = super().summary_lines()
        lines.append(
            "grouping: within-expert joint CRAFT "
            "(fc1.weight + fc1.bias + fc2.weight + fc2.bias per expert)"
        )
        return lines


def build_aggregator(cfg, model):
    return ExpertJointCRAFT(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
