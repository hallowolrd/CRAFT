"""Microbenchmark: where does the per-client training time go, and how much can we buy back."""

import sys
import time

import torch
import yaml
from omegaconf import OmegaConf

from fed.client import init_data_loader, init_optimizer
from fed.dataset import DatasetSplit, init_dataset
from fed.server import Server
from utils.utils import select_device, set_seed


def bench(cfg, dataset, server, n_repeat=10):
    split = DatasetSplit(dataset, 0)
    print(f"client 0 samples: {len(split)}")

    # 1. pure DataLoader + transform cost, no model.
    loader = init_data_loader(cfg, split)
    t0 = time.time()
    n_img = 0
    for _ in range(n_repeat):
        for batch in init_data_loader(cfg, split):
            n_img += batch[0].shape[0]
    dt = time.time() - t0
    print(f"[dataloader] {n_img} images in {dt:.3f}s -> {1000 * dt / n_img:.2f} ms/image")

    # 2. fwd+bwd only, batch already on GPU.
    model = server.model.train()
    x = torch.randn(20, 3, 32, 32, device=cfg.device)
    y = torch.randint(0, 10, (20,), device=cfg.device)
    opt = init_optimizer(cfg, model, 1)
    for _ in range(3):
        model.zero_grad()
        model.loss(model(x), y).backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_repeat):
        model.zero_grad()
        model.loss(model(x), y).backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"[fwd+bwd bs=20] {dt / n_repeat * 1000:.2f} ms/step")

    # 3. full local step loop as the client does it (loader + fwd/bwd).
    t0 = time.time()
    for _ in range(n_repeat):
        model_i = type(model)(**{}) if False else model
        loader = init_data_loader(cfg, split)
        opt = init_optimizer(cfg, model, 1)
        for batch in loader:
            data, labels = batch[0].to(cfg.device), batch[1].to(cfg.device)
            model.zero_grad()
            model.loss(model(data), labels).backward()
            opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"[full local loop] {dt / n_repeat * 1000:.2f} ms/client (1 epoch)")

    # 4. AMP variant of fwd+bwd.
    for dtype in (torch.bfloat16, torch.float16):
        for _ in range(3):
            with torch.autocast("cuda", dtype=dtype):
                model.zero_grad()
                model.loss(model(x), y).backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_repeat):
            with torch.autocast("cuda", dtype=dtype):
                model.zero_grad()
                model.loss(model(x), y).backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"[fwd+bwd bs=20 {str(dtype).split('.')[-1]}] {dt / n_repeat * 1000:.2f} ms/step")


def main():
    cfg = OmegaConf.create(yaml.safe_load(open(sys.argv[1])))
    cfg.dir_res = "/tmp/bench_out"
    set_seed(cfg.seed)
    select_device(cfg)
    dataset = init_dataset(cfg)
    server = Server(cfg)
    bench(cfg, dataset, server)


if __name__ == "__main__":
    main()
