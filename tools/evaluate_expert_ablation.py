"""Stage-2 expert ablation on the finished global model (inference only).

Loads ``final_model.pt`` from a diagnostic run, rebuilds the exact SwitchViT
architecture from that run's ``config.yaml``, and scores the official CIFAR-10
test split three ways:

* full model (reference),
* one expert silenced at a time (12 cases),
* one whole MoE layer silenced at a time (3 cases).

The router and the remaining experts are untouched: the original top-2 selection
and the raw softmax gate weights are kept, and the contribution of a silenced
expert is simply dropped (no renormalisation of the surviving expert).

Usage::

    PYTHONPATH=. python tools/evaluate_expert_ablation.py <run_dir>
    PYTHONPATH=. python tools/evaluate_expert_ablation.py <run_dir> --batch-size 256
"""

from __future__ import annotations

import csv
import json
import os
import sys
import types

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fed.dataset import init_dataset  # noqa: E402
from fed.federate import move_batch_to_device  # noqa: E402
from fed.nets import get_loss_func  # noqa: E402
from fed.switch_vit import MoEFFN, build_switch_vit  # noqa: E402
from utils.utils import select_device, set_seed  # noqa: E402


def resolve_run_dir(argv):
    if len(argv) < 2:
        raise SystemExit("usage: evaluate_expert_ablation.py <run_dir>")
    run_dir = argv[1]
    if not os.path.isdir(run_dir):
        raise SystemExit(f"not a directory: {run_dir}")
    return run_dir


def ablated_forward_factory(blocked):
    """Return a ``MoEFFN.forward`` that silently drops the ``blocked`` experts.

    Mirrors ``fed.switch_vit.MoEFFN.forward`` line for line: the same top-k
    selection, the same raw softmax weights, no capacity limit, no renormalisation.
    """

    def forward(self, x):
        batch, num_tokens, _ = x.shape
        logits = self.router(x)
        probs = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
        topk_prob, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        out = x.new_zeros(x.shape)
        for expert_id in range(self.num_experts):
            if expert_id in blocked:
                continue
            selected = topk_idx == expert_id
            token_mask = selected.any(dim=-1)
            if not bool(token_mask.any()):
                continue
            b_idx, n_idx = token_mask.nonzero(as_tuple=True)
            weights = (topk_prob * selected.to(topk_prob.dtype)).sum(dim=-1)[b_idx, n_idx]
            tokens = x[b_idx, n_idx]
            expert_out = self.experts[expert_id](tokens) * weights.unsqueeze(-1)
            out = out.index_put((b_idx, n_idx), expert_out, accumulate=True)
        return out

    return forward


class MoEAblator:
    """Temporarily silence experts inside every MoE block of a SwitchViT."""

    def __init__(self, model):
        self.model = model
        self.modules = []
        for name, module in model.named_modules():
            if isinstance(module, MoEFFN):
                self.modules.append((int(name.split(".")[1]) + 1, module))  # 1-based block
        self._original = {id(module): module.forward for _, module in self.modules}

    def apply(self, blocked_by_block):
        for block, module in self.modules:
            blocked = set(blocked_by_block.get(block, ()))
            module.forward = types.MethodType(ablated_forward_factory(blocked), module)

    def restore(self):
        for _, module in self.modules:
            module.forward = self._original[id(module)]


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            data, label = move_batch_to_device(batch, device)
            preds = model(data)
            loss = model.loss(preds, label)
            n = int(label.shape[0])
            loss_sum += float(loss.item()) * n
            correct += int((preds.argmax(dim=1) == label.view_as(preds.argmax(dim=1))).sum())
            total += n
    return correct / total, loss_sum / total


def main(argv):
    run_dir = resolve_run_dir(argv)
    cfg_path = os.path.join(run_dir, "config.yaml")
    state_path = os.path.join(run_dir, "final_model.pt")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"missing {cfg_path}")
    if not os.path.exists(state_path):
        raise SystemExit(f"missing {state_path}")

    cfg = OmegaConf.load(cfg_path)
    cfg.dir_res = run_dir
    cfg.results_root = None
    set_seed(int(getattr(cfg, "seed", 0)))
    select_device(cfg)
    dataset = init_dataset(cfg)

    # Build the architecture directly: ``init_model`` would create a fresh results
    # directory, which this read-only tool must not do.
    model = build_switch_vit(cfg)
    model.loss = get_loss_func(cfg)
    model.to(cfg.device)
    state = torch.load(state_path, map_location="cpu")
    model.load_state_dict({k: v.to(cfg.device) for k, v in state.items()})
    model.eval()

    loader = torch.utils.data.DataLoader(
        dataset["server_test"],
        batch_size=int(getattr(cfg, "server_eval_bs", 256)),
        shuffle=False,
        num_workers=0,
    )

    ablator = MoEAblator(model)
    blocks = [block for block, _ in ablator.modules]
    num_experts = int(getattr(cfg, "num_experts", 4))

    base_acc, base_loss = evaluate(model, loader, cfg.device)
    print(f"full model            | test acc {base_acc * 100:6.2f}% | loss {base_loss:.4f}")

    rows = []
    for block in blocks:
        for expert in range(num_experts):
            ablator.apply({block: {expert}})
            acc, loss = evaluate(model, loader, cfg.device)
            ablator.restore()
            rows.append(
                {
                    "ablation": "expert",
                    "block": block,
                    "expert": expert,
                    "name": f"Expert_Block{block}_E{expert}",
                    "test_acc": acc,
                    "test_loss": loss,
                    "delta_acc": base_acc - acc,
                    "delta_loss": loss - base_loss,
                }
            )
            print(
                f"  drop B{block}E{expert:<2d}        | test acc {acc * 100:6.2f}% | "
                f"loss {loss:.4f} | dAcc {100 * (base_acc - acc):+6.2f}pp | "
                f"dLoss {loss - base_loss:+.4f}"
            )

    for block in blocks:
        ablator.apply({block: set(range(num_experts))})
        acc, loss = evaluate(model, loader, cfg.device)
        ablator.restore()
        rows.append(
            {
                "ablation": "layer",
                "block": block,
                "expert": "",
                "name": f"Block{block}_all_experts",
                "test_acc": acc,
                "test_loss": loss,
                "delta_acc": base_acc - acc,
                "delta_loss": loss - base_loss,
            }
        )
        print(
            f"  drop all experts B{block}   | test acc {acc * 100:6.2f}% | loss {loss:.4f} | "
            f"dAcc {100 * (base_acc - acc):+6.2f}pp | dLoss {loss - base_loss:+.4f}"
        )

    ablator.apply({block: set(range(num_experts)) for block in blocks})
    acc, loss = evaluate(model, loader, cfg.device)
    ablator.restore()
    rows.append(
        {
            "ablation": "all",
            "block": "",
            "expert": "",
            "name": "all_experts",
            "test_acc": acc,
            "test_loss": loss,
            "delta_acc": base_acc - acc,
            "delta_loss": loss - base_loss,
        }
    )
    print(
        f"  drop every expert       | test acc {acc * 100:6.2f}% | loss {loss:.4f} | "
        f"dAcc {100 * (base_acc - acc):+6.2f}pp | dLoss {loss - base_loss:+.4f}"
    )

    out_dir = os.path.join(run_dir, "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "expert_ablation.csv")
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["ablation", "block", "expert", "name", "test_acc", "test_loss",
             "delta_acc", "delta_loss"]
        )
        for row in rows:
            writer.writerow(
                [
                    row["ablation"], row["block"], row["expert"], row["name"],
                    f"{row['test_acc']:.6f}", f"{row['test_loss']:.6f}",
                    f"{row['delta_acc']:.6f}", f"{row['delta_loss']:.6f}",
                ]
            )

    summary = {
        "run_dir": run_dir,
        "reference": {"test_acc": base_acc, "test_loss": base_loss},
        "experts": [r for r in rows if r["ablation"] == "expert"],
        "layers": [r for r in rows if r["ablation"] == "layer"],
        "all_experts": [r for r in rows if r["ablation"] == "all"],
    }
    json_path = os.path.join(out_dir, "expert_ablation_summary.json")
    with open(json_path, "w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    expert_rows = sorted(
        [r for r in rows if r["ablation"] == "expert"], key=lambda r: -r["delta_acc"]
    )
    print("\nmost important experts (largest accuracy drop when removed):")
    for row in expert_rows[:3]:
        print(f"  {row['name']:<20s} dAcc {100 * row['delta_acc']:+6.2f}pp")
    print("least important experts:")
    for row in expert_rows[-3:]:
        print(f"  {row['name']:<20s} dAcc {100 * row['delta_acc']:+6.2f}pp")
    print(f"\ncsv    -> {csv_path}")
    print(f"summary-> {json_path}")


if __name__ == "__main__":
    main(sys.argv)
