"""Two-weight FedAvg: shared tensors by sample count, expert tensors by activation count.

Both halves use the same plain weighted-average rule that the FedAvg baseline
uses (no CRAFT projection, no pinv solve). The only difference is where the
per-client weight comes from:

  * shared tensors (router, attention, LayerNorm, patch embedding, CLS token,
    position embedding, classifier)
        p_i = n_i / sum_j n_j          -- the client's number of training images
  * expert fc1/fc2 of blocks 1/3/5 x 4 experts
        p_i = c_i(b, e) / sum_j c_j(b, e)
                                       -- tokens client i dispatched to that
                                          layer/expert during local training

With ``server_lr = 1.0`` on both halves this isolates a single variable against
the sample-weighted FedAvg baseline: the source of the expert-side weight.

If a group receives zero tokens from every selected client the raw weights are
all zero; that group falls back to the sample-count weights (the behaviour the
FedAvg baseline would give it) and the event is counted and logged.
"""

from __future__ import annotations

import base
import torch
from typing import Dict, List, Sequence, Tuple

ALGORITHM_NAME = "expert_act_fedavg"


class ExpertActFedAvg(base.ExpertAggregator):
    """Sample-weighted FedAvg for shared tensors, activation-weighted for experts."""

    requires_activation_counts = True

    legacy_single_step = True

    def weight_mode(self, cfg):
        # Raw token weights and sample fallback are computed in Python precision.
        return "sample_count"

    def __init__(self, cfg, model: torch.nn.Module):
        super().__init__(cfg, model)
        self.slots = tuple(sorted({
            base.parse_expert_group_key(self.groups[i]["key"])
            for i in self.expert_group_ids
        }))
        self._rounds = 0
        self._fallback_rounds = 0
        self._first_log_done = False

    def _emit(self, lines: Sequence[str]) -> None:
        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            try:
                log = base.get_logger(dir_res)
                for line in lines:
                    log.info(line)
                return
            except OSError:
                pass
        for line in lines:
            print(line, flush=True)

    def _sample_alphas(self, server, selected: Sequence[int]) -> Dict[int, float]:
        raw = {int(cid): float(server.cfg.sample_weights[int(cid)]) for cid in selected}
        total = sum(raw.values())
        if total <= 0:
            raise ValueError("FedAvg requires at least one training sample.")
        return {cid: weight / total for cid, weight in raw.items()}

    def _expert_counts(self, counts: dict, client_id: int, layer: int, expert: int) -> float:
        per_layer = counts.get(client_id) or {}
        vector = per_layer.get(layer) or []
        if expert < len(vector):
            return float(vector[expert])
        return 0.0

    def _activation_alphas(
        self,
        selected: Sequence[int],
        counts: dict,
        sample_alphas: Dict[int, float],
    ) -> Tuple[Dict[Tuple[int, int], Dict[int, float]], List[Tuple[int, int]]]:
        alphas: Dict[Tuple[int, int], Dict[int, float]] = {}
        fallback: List[Tuple[int, int]] = []
        for slot in self.slots:
            layer, expert = slot
            raw = {
                int(cid): self._expert_counts(counts, int(cid), layer, expert)
                for cid in selected
            }
            total = sum(raw.values())
            if total <= 0:
                alphas[slot] = dict(sample_alphas)
                fallback.append(slot)
            else:
                alphas[slot] = {cid: value / total for cid, value in raw.items()}
        return alphas, fallback

    @torch.no_grad()
    def aggregate(self, server, res_clients: dict) -> None:
        selected = [int(cid) for cid in res_clients["selected_clients"]]
        counts = res_clients.get("expert_token_counts")
        if counts is None:
            raise KeyError(
                "expert_act_fedavg requires res_clients['expert_token_counts']; "
                "client-side dispatch counting was not enabled for this round."
            )

        sample_alphas = self._sample_alphas(server, selected)
        act_alphas, fallback = self._activation_alphas(selected, counts, sample_alphas)

        self._alphas = act_alphas
        try:
            super().aggregate(server, res_clients)
        finally:
            self._alphas = None
        self._log_round(selected, counts, act_alphas, sample_alphas, fallback)

    def aggregate_expert(self, ctx):
        alphas = self._alphas[ctx.block_id, ctx.expert_id]
        update = torch.zeros_like(ctx.client_updates[0])
        for cid, row in zip(ctx.client_ids, ctx.client_updates, strict=True):
            if alphas[cid]:
                update.add_(row, alpha=alphas[cid])
        return update

    def _log_round(
        self,
        selected: Sequence[int],
        counts: dict,
        act_alphas: Dict[Tuple[int, int], Dict[int, float]],
        sample_alphas: Dict[int, float],
        fallback: Sequence[Tuple[int, int]],
    ) -> None:
        self._rounds += 1
        if fallback:
            self._fallback_rounds += 1

        every = 0
        try:
            every = int(getattr(self.cfg, "save_freq", 25) or 25)
        except (TypeError, ValueError):
            every = 25
        periodic = every > 0 and self._rounds % every == 0
        if self._first_log_done and not periodic:
            return
        self._first_log_done = True

        lines = [
            f"expert_act_fedavg | round {self._rounds} | clients {len(selected)} | "
            f"fallback groups {len(fallback)} | fallback rounds {self._fallback_rounds}"
        ]
        layers = sorted({slot[0] for slot in self.slots})
        for layer in layers:
            experts = [slot for slot in self.slots if slot[0] == layer]
            tokens = []
            gaps = []
            zero_total = 0
            for slot in experts:
                layer_index, expert_index = slot
                per_client = [
                    self._expert_counts(counts, int(cid), layer_index, expert_index)
                    for cid in selected
                ]
                tokens.append(int(sum(per_client)))
                zero_total += sum(1 for value in per_client if value == 0)
                gaps.append(
                    max(
                        abs(act_alphas[slot][int(cid)] - sample_alphas[int(cid)])
                        for cid in selected
                    )
                )
            lines.append(
                f"  block {layer}: tokens per expert {tokens} | "
                f"zero-count clients {zero_total}/{len(selected) * len(experts)} | "
                f"max |act weight - sample weight| "
                + " ".join(f"{gap:.4f}" for gap in gaps)
            )
        if fallback:
            lines.append(f"  growth check: groups on sample fallback {sorted(fallback)}")
        self._emit(lines)


def build_aggregator(cfg, model):
    return ExpertActFedAvg(cfg, model)


def main():
    return base.main(ALGORITHM_NAME, build_aggregator)


if __name__ == "__main__":
    raise SystemExit(main())
