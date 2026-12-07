"""How far does each client drift from the broadcast global model in one round?

The weight matcher can only change anything if client uploads differ in a
*permutation* sense.  This measures the plain relative L2 drift
``||theta_i - theta_t|| / ||theta_t||`` for every upload of a dumped round, and
separately for the MoE sub-tree only, so the size of the "room for correction"
is stated as a number instead of an argument.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.wm import moe_prefixes  # noqa: E402


def flat_norm(tensors):
    return float(torch.sqrt(sum(v.double().pow(2).sum() for v in tensors)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = []
    for path in args.dump:
        dump = torch.load(path, map_location="cpu", weights_only=False)
        g = dump["global"]
        prefixes = moe_prefixes(g)
        keys_all = [k for k, v in g.items() if v.is_floating_point()]
        keys_moe = [k for k in keys_all if any(k.startswith(p + ".") for p in prefixes)]

        norm_g_all = flat_norm([g[k] for k in keys_all])
        norm_g_moe = flat_norm([g[k] for k in keys_moe])

        rows = []
        for cid, st in dump["clients"].items():
            d_all = [st[k].to(g[k].dtype) - g[k] for k in keys_all]
            d_moe = [st[k].to(g[k].dtype) - g[k] for k in keys_moe]
            rows.append(
                {
                    "client": int(cid),
                    "rel_drift_all": flat_norm(d_all) / max(norm_g_all, 1e-12),
                    "rel_drift_moe": flat_norm(d_moe) / max(norm_g_moe, 1e-12),
                }
            )

        allv = np.array([r["rel_drift_all"] for r in rows])
        moev = np.array([r["rel_drift_moe"] for r in rows])
        rec = {
            "dump": path,
            "round": int(dump["round"]),
            "n_clients": len(rows),
            "moe_prefixes": prefixes,
            "n_param_tensors_all": len(keys_all),
            "n_param_tensors_moe": len(keys_moe),
            "moe_share_of_param_l2": norm_g_moe / max(norm_g_all, 1e-12),
            "rel_drift_all": {
                "mean": float(allv.mean()), "median": float(np.median(allv)),
                "min": float(allv.min()), "max": float(allv.max()),
                "p95": float(np.percentile(allv, 95)),
            },
            "rel_drift_moe": {
                "mean": float(moev.mean()), "median": float(np.median(moev)),
                "min": float(moev.min()), "max": float(moev.max()),
                "p95": float(np.percentile(moev, 95)),
            },
            "per_client": rows,
        }
        out.append(rec)
        print(
            f"round {rec['round']:>4}  clients {rec['n_clients']}  "
            f"drift(all) mean {allv.mean()*100:.3f}%  max {allv.max()*100:.3f}%   "
            f"drift(moe) mean {moev.mean()*100:.3f}%  max {moev.max()*100:.3f}%",
            flush=True,
        )

    with open(args.out, "w") as f:
        json.dump({"rounds": out}, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
