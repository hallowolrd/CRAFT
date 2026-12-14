"""Where does a federated round actually spend its time, by model size?

Times, for dim 128 / 192 / 256, on the same GPU:
  * 250 SGD steps at bs=20 (the training work of one round: 10 clients x 25 batches)
  * one 10k-image evaluation pass (the per-round server eval)
  * one client state_dict() + deepcopy round-trip (the per-client bookkeeping)

Usage::  PYTHONPATH=. python tools/bench_model_size.py
"""

import copy
import time

import torch
from omegaconf import OmegaConf

from fed.nets import init_model

BASE = "cfgs/cifar10_switch_vit_official.yaml"


def build(dim):
    cfg = OmegaConf.load(BASE)
    cfg.model = "switch_vit"
    cfg.dim = dim
    cfg.num_classes = 10
    cfg.device = "cuda"
    cfg.results_root = "/tmp/bench_model_size"
    model = init_model(cfg)
    return model


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    data = torch.randn(20, 3, 32, 32, device="cuda")
    label = torch.randint(0, 10, (20,), device="cuda")
    test_data = torch.randn(256, 3, 32, 32, device="cuda")

    print(f"{'model':>12s} {'params':>12s} {'12.5k samples':>14s} {'10k eval':>10s} {'copy x10':>9s}")
    for dim in (128, 192, 256):
        model = build(dim)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.0)

        def train_steps():
            for _ in range(250):
                model.zero_grad()
                out = model(data)
                model.loss(out, label).backward()
                opt.step()

        def eval_pass():
            model.eval()
            with torch.inference_mode():
                for _ in range(40):
                    model(test_data)
            model.train()

        def copy_round():
            for _ in range(10):
                clone = copy.deepcopy(model)
                _ = clone.state_dict()
            del clone

        params = sum(p.numel() for p in model.parameters())
        t_train = timeit(train_steps)
        t_eval = timeit(eval_pass)
        t_copy = timeit(copy_round, repeat=1)
        print(
            f"{dim:>12d} {params:>12,d} {t_train:>13.2f}s {t_eval:>9.2f}s {t_copy:>8.2f}s"
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
