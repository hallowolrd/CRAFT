"""Batch-size and compile sweep: how to make the SwitchViT step cheaper."""

import sys
import time

import torch
import yaml
from omegaconf import OmegaConf

from fed.client import init_optimizer
from fed.dataset import init_dataset
from fed.server import Server
from utils.utils import select_device, set_seed


def measure(model, cfg, x, y, opt, n=15, warmup=3):
    for _ in range(warmup):
        model.zero_grad()
        model.loss(model(x), y).backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model.zero_grad()
        model.loss(model(x), y).backward()
        opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def main():
    cfg = OmegaConf.create(yaml.safe_load(open(sys.argv[1])))
    cfg.dir_res = "/tmp/bench_out"
    set_seed(cfg.seed)
    select_device(cfg)
    dataset = init_dataset(cfg)
    server = Server(cfg)
    model = server.model.train()
    opt = init_optimizer(cfg, model, 1)

    print("device:", torch.cuda.get_device_name(0))
    print(f"{'bs':>5} {'ms/step':>9} {'ms/sample':>10} {'samples/s':>10}")
    for bs in (20, 32, 64, 128, 256):
        x = torch.randn(bs, 3, 32, 32, device=cfg.device)
        y = torch.randint(0, 10, (bs,), device=cfg.device)
        ms = measure(model, cfg, x, y, opt)
        print(f"{bs:>5} {ms:>9.2f} {ms / bs:>10.3f} {1000 * bs / ms:>10.0f}")

    try:
        print("\n--- torch.compile (default mode) at bs=20 ---")
        model_c = torch.compile(server.model.train())
        opt_c = init_optimizer(cfg, server.model, 1)
        x = torch.randn(20, 3, 32, 32, device=cfg.device)
        y = torch.randint(0, 10, (20,), device=cfg.device)
        ms = measure(model_c, cfg, x, y, opt_c, n=10, warmup=3)
        print(f"bs=20 compiled: {ms:.2f} ms/step")
    except Exception as exc:  # noqa: BLE001
        print("compile failed:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
