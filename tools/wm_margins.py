"""How much permutation misalignment is actually available to be corrected?

For every client upload of one round this reports, per MoE block:

* expert level - the Gram cost of the identity pairing versus the *best* of the 23
  non-identity pairings.  ``expert_margin_ratio = best_nonid / identity`` > 1 means
  the identity is the cheapest assignment, i.e. the client really is in the global
  slots.  The ratio says how close the runner-up is.
* hidden level - for the Git-Re-Basin score matrix, the per-unit margin between the
  diagonal entry and the best off-diagonal competitor in the same row.  If the
  diagonal wins every row the Hungarian solve is provably the identity.

This is a *diagnostic* on the same data the aggregator sees; it does not change
any result.  It answers "after a shared initialisation, how much is left for
permutation matching to fix?".

Usage::

    python tools/wm_margins.py --dump <round_%.pt> --out <json> [--limit 100]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.wm import (expert_cost_matrix, expert_keys, hidden_cost_matrix,  # noqa: E402
                    moe_prefixes, num_experts)


def best_non_identity_assignment(cost: np.ndarray) -> tuple[float, list[int]]:
    n = cost.shape[0]
    best, best_perm = np.inf, None
    for perm in itertools.permutations(range(n)):
        if list(perm) == list(range(n)):
            continue
        value = float(sum(cost[j, int(perm[j])] for j in range(n)))
        if value < best:
            best, best_perm = value, list(perm)
    return best, best_perm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    dump = torch.load(args.dump, map_location="cpu", weights_only=False)
    ref = dump["global"]
    prefixes = moe_prefixes(ref)

    expert_ratios, identity_expert, hidden_viol_rows, hidden_margins = [], 0, [], []
    per_client = []
    client_ids = sorted(dump["clients"])[: args.limit]

    for cid in client_ids:
        cli = dump["clients"][cid]
        row = {"client": int(cid), "blocks": {}}
        for prefix in prefixes:
            cost = expert_cost_matrix(ref, cli, prefix)
            n = cost.shape[0]
            identity_cost = float(np.trace(cost))
            best_nonid, best_perm = best_non_identity_assignment(cost)
            ratio = float(best_nonid / identity_cost) if identity_cost > 1e-12 else float("inf")
            expert_ratios.append(ratio)
            if best_nonid >= identity_cost:
                identity_expert += 1

            n_h, viol, margins = num_experts(ref, prefix), 0, []
            for slot in range(n_h):
                w1r, b1r, w2r = (ref[k] for k in expert_keys(prefix, slot)[:3])
                w1c, b1c, w2c = (cli[k] for k in expert_keys(prefix, slot)[:3])
                score = hidden_cost_matrix(w1r, b1r, w2r, w1c, b1c, w2c)
                diag = score.diagonal()
                masked = score.clone()
                masked.fill_diagonal_(-float("inf"))
                off = masked.max(dim=1).values
                margin = (diag - off).float()
                margins.append(margin)
                viol += int((margin <= 0).sum().item())
            allm = torch.cat(margins)
            hidden_margins.append(allm)
            hidden_viol_rows.append(viol / float(allm.numel()))

            row["blocks"][prefix] = {
                "identity_cost": identity_cost,
                "best_non_identity_cost": float(best_nonid),
                "best_non_identity_perm": best_perm,
                "identity_is_cheapest": bool(best_nonid >= identity_cost),
                "margin_ratio": ratio,
                "hidden_rows_not_diagonal_max_pct": 100.0 * viol / float(allm.numel()),
            }
        per_client.append(row)

    margins_all = torch.cat(hidden_margins).numpy()
    rel = margins_all / np.maximum(np.abs(margins_all).max(), 1e-12)
    out = {
        "dump": args.dump,
        "round": int(dump["round"]),
        "clients": len(client_ids),
        "n_moe_blocks": len(prefixes),
        "expert": {
            "n_pairs": len(expert_ratios),
            "identity_cheapest_pct": 100.0 * identity_expert / max(len(expert_ratios), 1),
            "margin_ratio_min": float(np.min(expert_ratios)) if expert_ratios else None,
            "margin_ratio_median": float(np.median(expert_ratios)) if expert_ratios else None,
            "margin_ratio_max": float(np.max(expert_ratios)) if expert_ratios else None,
            "margin_ratio_p05": float(np.percentile(expert_ratios, 5)) if expert_ratios else None,
        },
        "hidden": {
            "units": int(margins_all.size),
            "rows_not_diagonal_max_pct": 100.0 * float(np.mean(hidden_viol_rows)),
            "margin_median": float(np.median(margins_all)),
            "margin_min": float(np.min(margins_all)),
            "margin_max": float(np.max(margins_all)),
            "margin_p01": float(np.percentile(margins_all, 1)),
            "margin_positive_pct": 100.0 * float((margins_all > 0).mean()),
        },
        "per_client": per_client,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"round {out['round']}  clients {out['clients']}  blocks {out['n_moe_blocks']}")
    print(f"expert: identity cheapest in {out['expert']['identity_cheapest_pct']:.1f}% of pairs; "
          f"margin ratio min={out['expert']['margin_ratio_min']:.3f} "
          f"median={out['expert']['margin_ratio_median']:.3f} "
          f"p05={out['expert']['margin_ratio_p05']:.3f}")
    print(f"hidden: {out['hidden']['units']} units, rows where diagonal is not the row max: "
          f"{out['hidden']['rows_not_diagonal_max_pct']:.4f}%; "
          f"margin median={out['hidden']['margin_median']:.3e} "
          f"p01={out['hidden']['margin_p01']:.3e}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
