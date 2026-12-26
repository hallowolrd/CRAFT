"""CRAFT federated learning 公共基础模块。

负责统一配置管理、数据处理、图像和文本模型构建、客户端本地训练、服务端协调、
训练循环、日志记录、结果落盘，以及 CRAFT 投影求解器等公共聚合原语。
具体专家聚合策略放在同目录下的算法文件里，通过 ``base.main(...)`` 注入。
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytz
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# ============================================================================
# 0. 默认配置与公共常量
# ============================================================================

# 默认实验配置（所有键保持扁平，便于 cfg yaml 和命令行覆盖）。
DEFAULT_CONFIG = {
    "dir": "cfgs",
    "jobid": 0,
    # ---- 实验运行 ----
    "seed": 77,
    "T": 500,
    "device": "cuda",
    "output_dir": "outputs",
    "run_name": "auto",  # auto = 算法名；重名自动加 _v2/_v3
    "log_clients": True,
    "save_freq": 25,

    # ---- 数据集 / 模型 ----
    "dataset": "cifar10",
    "model": "switch_vit",
    "data_protocol": "cifar10_official",
    "server_eval_bs": 256,
    "dataset_root": None,

    # ---- SwitchViT 模型结构 ----
    "input_size": 32,
    "patch_size": 4,
    "in_chans": 3,
    "dim": 128,
    "depth": 6,
    "num_heads": 4,
    "mlp_ratio": 4.0,
    "num_experts": 8,
    "top_k": 1,
    "moe_layers": [1, 3, 5],  # 0-based，对应第 2/4/6 个 block
    "capacity_factor": 0.0,
    "token_dropping": False,
    "aux_loss_coef": 0.0,

    # ---- 客户端采样与数据划分 ----
    "m": 200,
    "frac": 20,
    "partition": "dir",  # iid 或 dir(dirichlet)
    "dir_alpha": 0.1,
    "balance": 0,

    # ---- 服务端聚合 ----
    "server_lr": 0.1,
    "shared_server_lr": 1.0,
    "shared_step_policy": "legacy",  # preserve old FedAvg commands
    "expert_rho_mode": "sample_count",  # sample_count / activation_count / uniform / *_unnorm / sample_activation_count*
    "log_expert_dispatch": True,

    # ---- 客户端本地训练 ----
    "E": 1,
    "bs": 20,
    "lr": 0.005,
    "lr_decay": 0.999,
    "lr_schedule": "exp",  # exp 或 cosine
    "lr_min": 0.0,
}

# Classes, official train size, official test size. SST uses sentence roots only.
# Dataset source and client-side splits. The test split stays on the server.
_SHORT_TEXT = {
    "snips": ("monologg/JointBERT/data/snips", ("train", "dev")),
    "emotion": ("dair-ai/emotion/split", ("train", "validation")),
    "trec6": ("CogComp/TREC-QC", ("train",)),
    "subj": ("SetFit/subj", ("train",)),
}
DATASETS = {
    "snips": (7, 13784, 700),
    "emotion": (6, 18000, 2000),
    "trec6": (6, 5452, 500),
    "subj": (2, 8000, 2000),
    "cifar10": (10, 50000, 10000),
    "cifar100": (100, 50000, 10000),
    "cinic10": (10, 180000, 90000),
    "agnews": (4, 120000, 7600),
    "sst2": (2, 67349, 872),
    "sst5": (5, 9645, 2210),
    "obqa": (4, 5457, 500),
    "wic": (2, 5428, 638),
    "boolq": (2, 9427, 3270),
}
TEXT_LENGTHS = {**dict.fromkeys(_SHORT_TEXT, 64), "agnews": 128, "sst2": 64, "sst5": 64,
                "obqa": 128, "wic": 128, "boolq": 256}
SUPPORTED_PROTOCOLS = {f"{name}_official" for name in DATASETS}


# 专家 FFN 参数名与 group key 的匹配模式。
EXPERT_PARAM_PATTERN = re.compile(
    r"^blocks\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\.fc[12]\.(?:weight|bias)$"
)
EXPERT_GROUP_KEY_PATTERN = re.compile(
    r"^blocks\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\.fc[12]$"
)


# ============================================================================
# 1. 通用工具（原 utils/utils.py）
# ============================================================================


def _repo_root():
    """Return the repository root regardless of the current working directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed):
    """Set random seeds for reproducibility across all random number generators."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def algorithm_defaults(algorithm_name):
    """Resolve only the selected entry's preset, including programmatic load_cfg calls."""
    if algorithm_name == "expert_e7":
        from expert_manifold import ALGORITHM_DEFAULTS
    elif algorithm_name == "expert_semantic_bias":
        from expert_semantic_bias import ALGORITHM_DEFAULTS
    else:
        return {}
    return ALGORITHM_DEFAULTS


def load_cfg(arg, algorithm_name: str):
    """The entry script owns the algorithm identity, including when reusing old YAML."""
    if not isinstance(algorithm_name, str) or not algorithm_name.strip():
        raise ValueError("An algorithm_name is required from the entry script")
    algorithm_name = algorithm_name.strip().lower()
    arg_cmd = vars(arg)

    # Explicit CLI > YAML > algorithm preset > dataset preset > common defaults.
    user = OmegaConf.load(arg.cfg) if getattr(arg, "cfg", None) else OmegaConf.create({})
    cli = {k: v for k, v in arg_cmd.items() if v is not None}
    overrides = OmegaConf.merge(user, cli)
    name = _normalize_dataset_name(overrides.get("dataset", DEFAULT_CONFIG["dataset"]))
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name}. Choose from {tuple(DATASETS)}")
    text = name in TEXT_LENGTHS
    small = name in ("sst2", "sst5")
    paired = name in ("obqa", "wic", "boolq")
    model = "switch_transformer" if text else "switch_vit"
    vision_small8 = not text and str(overrides.get("model", "")).lower() == "switch_vit_small8"
    if vision_small8:
        model = "switch_vit_small8"
    optimizer = str(overrides.get("optimizer", "sgd")).lower()
    if optimizer not in ("adamw", "sgd"):
        raise ValueError("optimizer must be adamw or sgd")
    preset = dict(model=model, data_protocol=f"{name}_official",
                  min_samples=5 if small or paired or name in _SHORT_TEXT else 20, lr=0.0003 if optimizer == "adamw" else 0.005,
                  weight_decay=0.01 if optimizer == "adamw" else 0.0)
    if name != "cifar10":
        preset["shared_step_policy"] = "unified"
    if text:
        if overrides.get("text_arch", "small8") != "small8":
            raise ValueError("Only text_arch=small8 is supported")
        preset.update(max_length=TEXT_LENGTHS[name], vocab_size=30522, text_arch="small8")
    elif "text_arch" in overrides:
        raise ValueError("text_arch only applies to text datasets")
    if name in ("obqa", "boolq"):
        preset.update(server_eval_bs=64)
    if text or vision_small8:
        preset.update(num_experts=8, top_k=1, dropout=0.1, attention_dropout=0.1,
                      aux_loss_coef=0.01)
    elif overrides.get("aux_loss_coef", 0):
        raise ValueError("Nonzero aux_loss_coef requires a Small-8 model")
    cfg = OmegaConf.merge(DEFAULT_CONFIG, preset, algorithm_defaults(algorithm_name), overrides)
    if text or vision_small8:
        if cfg.top_k != 1 or cfg.num_experts != 8 or cfg.num_heads < 1 or cfg.dim % cfg.num_heads:
            raise ValueError("small8 requires 8 experts, Top-1 and dim divisible by num_heads")
        sparse = set(cfg.moe_layers)
        if not sparse or len(sparse) != len(cfg.moe_layers) or not sparse.issubset(range(cfg.depth)):
            raise ValueError("small8 requires valid sparse layer indices")
        if cfg.aux_loss_coef < 0 or cfg.token_dropping or cfg.capacity_factor:
            raise ValueError("small8 requires nonnegative aux_loss_coef and unlimited capacity")
    if text:
        cfg.embedding_dim = cfg.get("embedding_dim", cfg.dim)
        if type(cfg.embedding_dim) is not int or cfg.embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
    elif "embedding_dim" in overrides:
        raise ValueError("embedding_dim only applies to text datasets")
    cfg.lr_schedule = str(cfg.lr_schedule).lower()
    if cfg.lr_schedule not in ("exp", "cosine"):
        raise ValueError("lr_schedule must be exp or cosine")
    if cfg.lr_schedule == "cosine":
        cfg.lr_min = float(cfg.lr_min)
        if not 0 <= cfg.lr_min <= float(cfg.lr) < float("inf"):
            raise ValueError("Cosine annealing requires 0 <= lr_min <= lr with finite rates")
    cfg.dataset, cfg.optimizer = name, optimizer
    cfg.num_classes = DATASETS[name][0]
    if str(cfg.model).lower().replace("_", "") != model.replace("_", ""):
        raise ValueError(f"{name} requires {model}")
    cfg.model = model
    if cfg.min_samples < 1 or (text and cfg.max_length < 3):
        raise ValueError("Require min_samples >= 1 and text max_length >= 3")

    if paired and cfg.max_length < (9 if name == "wic" else 5):
        raise ValueError(f"Insufficient --max_length for {name}")

    cfg.alg = algorithm_name

    if arg_cmd.get("shared_server_lr") is not None:
        cfg.shared_step_policy = "unified"
    if cfg.shared_step_policy not in ("legacy", "unified"):
        raise ValueError("shared_step_policy must be legacy or unified")

    cfg_protocol = str(getattr(cfg, "data_protocol", "") or "").lower()
    if cfg_protocol != f"{name}_official":
        raise ValueError(
            f"Unsupported data protocol: {cfg.data_protocol}. "
            f"Supported protocols: {', '.join(sorted(SUPPORTED_PROTOCOLS))}."
        )
    cfg.data_protocol = cfg_protocol

    return cfg


def save_config(cfg, file_name="config_used"):
    """Save configuration to a YAML file in the run directory."""
    path = os.path.join(cfg.dir_res, file_name + ".yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cfg_to_save = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for derived_key in ("rho", "sample_weights"):
        if derived_key in cfg_to_save:
            del cfg_to_save[derived_key]
    buffer = io.StringIO()
    OmegaConf.save(config=cfg_to_save, f=buffer)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# 实验记录文件：仅用于查看，不作为训练输入配置。\n\n")
        fh.write(buffer.getvalue())


def apply_model_state(model, state):
    """Copy a state mapping into a model without checkpoint/resume APIs."""
    current_state = model.state_dict()
    with torch.no_grad():
        for key, value in state.items():
            if key not in current_state:
                raise KeyError(f"Unexpected model state key: {key}")
            target = current_state[key]
            source = value.detach() if torch.is_tensor(value) else torch.as_tensor(value)
            target.copy_(source.to(device=target.device, dtype=target.dtype))


def get_logger(dir_res, log_to_console=True):
    """Create and configure a dual-output logger for experiment logging."""
    dir_log = os.path.join(dir_res, "train.log")

    log = logging.getLogger(dir_log)
    log.setLevel(logging.INFO)

    if log.handlers:
        log.handlers.clear()

    file_handler = logging.FileHandler(dir_log)
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(file_handler)

    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(console_handler)

    log.propagate = False

    return log


def get_time_stamp(time_zone="Europe/Berlin"):
    """Generate a timezone-aware timestamp string for unique experiment identification."""
    tz = pytz.timezone(time_zone)
    test_time = datetime.now(tz).strftime("%Y%m%d-%H%M%S-%f")
    return test_time


def _safe_run_name(value):
    """Convert a run name into a filesystem-friendly directory name."""
    text = str(value).strip()
    text = text.replace(".", "p")
    text = text.replace("-", "m")
    text = re.sub(r"[^A-Za-z0-9_]+", "_", text)
    text = re.sub(r"_+", "_", text)
    text = text.strip("_")
    return text or "run"


def _reserve_run_dir(output_dir, run_name):
    """Atomically reserve a unique run directory: name, name_v2, name_v3, ..."""
    os.makedirs(output_dir, exist_ok=True)
    index = 1
    while True:
        candidate = run_name if index == 1 else f"{run_name}_v{index}"
        run_dir = os.path.join(output_dir, candidate)
        try:
            os.mkdir(run_dir)
        except FileExistsError:
            index += 1
            continue
        return candidate, run_dir


def create_folder(cfg):
    """Create ``outputs/<run_name>/`` for the run (fl_moe style)."""
    raw_run_name = getattr(cfg, "run_name", "auto")
    if raw_run_name is None or str(raw_run_name).strip().lower() in {"", "auto", "none", "null"}:
        legacy_tag = getattr(cfg, "tag", None)
        raw_run_name = (
            legacy_tag
            if legacy_tag is not None and str(legacy_tag).strip() != ""
            else getattr(cfg, "alg", "run")
        )
    run_name = _safe_run_name(raw_run_name)
    output_dir = getattr(cfg, "output_dir", "outputs") or "outputs"
    if not os.path.isabs(str(output_dir)):
        output_dir = os.path.join(_repo_root(), str(output_dir))
    run_name, run_dir = _reserve_run_dir(str(output_dir), run_name)
    cfg.run_name = run_name
    cfg.run_dir = run_dir
    cfg.dir_res = run_dir
    cfg.tag = run_name
    return run_dir


def select_device(cfg):
    """Auto-detect and select the best available compute device."""
    if torch.cuda.is_available():
        if "cuda" not in cfg.device:
            cfg.device = "cuda"
    elif torch.backends.mps.is_available():
        cfg.device = "mps"
    else:
        cfg.device = "cpu"


def get_label(cfg):
    """Generate a descriptive label string encoding key experiment parameters."""
    lr = "{:.0e}".format(cfg.lr).replace("e-0", "e-")

    partition = getattr(cfg, "partition", "iid")
    if partition == "dir":
        split_tag = f"dir{getattr(cfg, 'dir_alpha', 'na')}"
    else:
        split_tag = "iid"

    label = (
        f"{cfg.dataset}_{cfg.model}_{cfg.alg}_m-{cfg.m}_T-{cfg.T}_"
        f"{split_tag}_fr-{cfg.frac}_"
        f"E-{cfg.E}_bs-{cfg.bs}_lr-{lr}"
    )
    return label


# ============================================================================
# 2. 命令行参数（原 utils/args.py）
# ============================================================================


def args_parser(algorithm_name=None):
    """Parse command-line arguments for federated learning experiments."""
    args = argparse.ArgumentParser()

    args.add_argument("--cfg", default=None, type=str, help="path to the config")
    args.add_argument(
        "--output_dir", "--output-dir", dest="output_dir", type=str,
        help="output root directory (default: outputs)",
    )
    args.add_argument(
        "--run_name", "--run-name", dest="run_name", type=str,
        help="run directory name under output_dir (default: auto = algorithm name)",
    )
    # Accept old launch commands without advertising an algorithm selector.
    args.add_argument("--alg", type=str, help=argparse.SUPPRESS)
    args.add_argument("--server_lr", type=float, help="Expert aggregation step")
    args.add_argument("--shared_server_lr", type=float,
                      help="Explicit shared FedAvg step for all split baselines, including FedAvg")
    args.add_argument("--bs", type=int, help="size of local mini-batches")
    args.add_argument("--E", type=int, help="number of epochs")
    args.add_argument("--T", type=int, help="number of training rounds")
    args.add_argument("--lr", type=float, help="initial local learning rate")
    args.add_argument("--lr_schedule", type=str.lower, choices=("exp", "cosine"),
                      help="Local learning rate schedule by communication round (default: exp)")
    args.add_argument("--lr_min", type=float,
                      help="Final local learning rate at round T for cosine (default: 0)")
    args.add_argument("--seed", type=int, help="seed")
    args.add_argument("--min_samples", type=int, help="minimum training samples per client")
    args.add_argument("--max_length", type=int, help="maximum text tokens including CLS and SEP")
    args.add_argument("--optimizer", type=str.lower, choices=["sgd", "adamw"])
    args.add_argument("--weight_decay", type=float)
    args.add_argument("--dataset_root", type=str, help="dataset cache directory")
    args.add_argument("--dataset", type=str, help="name of the dataset")
    args.add_argument("--m", type=int, help="number of users")
    args.add_argument("--frac", type=float, help="active clients per round")
    args.add_argument("--partition", type=str, help="data partition: iid or dir (dirichlet)")
    args.add_argument("--dir_alpha", type=float, help="Dirichlet alpha for non-iid splits")
    args.add_argument("--balance", type=str2bool, help="balance dataset separation")
    args.add_argument("--text_arch", choices=["small8"], help="Text encoder (small8)")
    args.add_argument("--aux_loss_coef", type=float, help="Switch-Small-8 balance coefficient")
    args.add_argument("--embedding_dim", type=int, help="Text embedding width (defaults to dim)")
    args.add_argument("--dim", type=int, help="Switch ViT hidden width (default 128, previously 256)")
    args.add_argument("--model", type=str, help="switch_vit, switch_vit_small8 or switch_transformer")
    args.add_argument("--tag", type=str, help="tag for saving")
    args.add_argument("--debug", type=str2bool, help="debug mode")
    args.add_argument(
        "--expert_rho_mode",
        type=str,
        choices=[
            "sample_count",
            "activation_count",
            "uniform",
            "sample_count_unnorm",
            "activation_count_unnorm",
            "uniform_unnorm",
            "sample_activation_count",
            "sample_activation_count_normalized",
        ],
        help="rho source for CRAFT alignment targets: 'sample_count' (train images, "
        "default), 'activation_count' (tokens dispatched to that layer/expert in "
        "the round), 'uniform' (equal target 1/K for every selected client), "
        "'*_unnorm' variants use global-share targets that sum to < 1 over selected "
        "clients and the solver does not renormalize them, 'sample_activation_count' "
        "multiplies the selected-client sample share by the selected-client token "
        "share per expert group (not renormalized), and its '_normalized' variant "
        "normalizes that product to sum to 1 over clients",
    )
    args.add_argument(
        "--log_expert_dispatch",
        type=str2bool,
        help="record how many tokens each expert of each MoE block received, every "
        "round, in summary.json / train.log; default true",
    )
    args.add_argument("--dir", type=str, help="Directory for repeat cfg files")
    args.add_argument("--jobid", type=int, help="Cluster job ID")

    # Shared keys already have their own parsers. Only register private numeric
    # options for this entry. Unspecified values must not override YAML.
    private = {key: value for key, value in algorithm_defaults(algorithm_name).items()
               if key not in DEFAULT_CONFIG}
    if private:
        group = args.add_argument_group(algorithm_name)
        for key, value in private.items():
            group.add_argument(f"--{key}", type=type(value), default=argparse.SUPPRESS,
                               help=f"algorithm default: {value}")
    return args.parse_args()


def str2bool(str):
    """Convert a string representation to a boolean value."""
    if isinstance(str, bool):
        return str

    if str.lower() in ["yes", "true", "t", "y", "1"]:
        return True
    elif str.lower() in ["no", "false", "f", "n", "0"]:
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


# ============================================================================
# 3. 数据集加载与划分（原 fed/dataset.py）
# ============================================================================


def _dataset_root(cfg=None):
    """Resolve the default dataset cache directory under the repository root."""
    configured_root = None
    if cfg is not None:
        configured_root = getattr(cfg, "dataset_root", None)
        if configured_root is None:
            configured_root = getattr(cfg, "data_root", None)

    if configured_root:
        configured_root = os.path.expandvars(os.path.expanduser(str(configured_root)))
        if not os.path.isabs(configured_root):
            configured_root = os.path.join(_repo_root(), configured_root)
        return os.path.abspath(configured_root)

    return os.path.join(_repo_root(), "dataset")


def _resolve_partition(cfg):
    """Resolve and normalize the partition type from configuration."""
    partition = str(getattr(cfg, "partition", "") or "").lower()
    if not partition:
        partition = "iid"
    if partition in {"dirichlet", "dir"}:
        return "dir"
    if partition in {"iid"}:
        return "iid"
    raise ValueError(f"Unknown partition type: {partition}")


def _normalize_dataset_name(dataset_name):
    """Normalize dataset aliases to canonical internal names."""
    if dataset_name is None:
        return dataset_name
    name = re.sub(r"[-_ ]", "", str(dataset_name).lower())
    return {"openbookqa": "obqa", "trec": "trec6"}.get(name, name)


def _as_numpy(array_like):
    """Convert a tensor or array-like object to a NumPy array."""
    if torch.is_tensor(array_like):
        return array_like.cpu().numpy()
    return np.array(array_like)


def _extract_arrays(dataset):
    """Extract raw data and label arrays from various dataset types."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        indices = np.asarray(dataset.indices)
        data, labels = _extract_arrays(base)
        return data[indices], labels[indices]

    if hasattr(dataset, "data") and hasattr(dataset, "targets"):
        data = _as_numpy(dataset.data)
        labels = _as_numpy(dataset.targets)
        return data, labels.astype(np.int64)

    if hasattr(dataset, "data") and hasattr(dataset, "labels"):
        data = _as_numpy(dataset.data)
        labels = _as_numpy(dataset.labels)
        return data, labels.astype(np.int64)

    raise ValueError("Unsupported dataset type for array extraction.")


def _split_iid_indices(labels, num_clients, rng):
    """Partition data indices with an IID strategy."""
    indices = np.arange(len(labels))
    # Shuffle once globally, then split evenly so each client receives a random IID slice.
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return {i: np.array(splits[i], dtype=np.int64) for i in range(num_clients)}


def _split_dirichlet_indices(
    labels,
    num_clients,
    num_classes,
    alpha,
    rng,
    balance=True,
    max_retry=200,
):
    """Partition data indices with a Dirichlet distribution for non-IID heterogeneity."""
    min_size = 0
    num_samples = len(labels)
    # In balanced mode, aim for at least one sample per class when feasible.
    raw_min_target = num_classes if balance else 1
    max_feasible_target = num_samples // max(1, int(num_clients))
    min_target = min(raw_min_target, max_feasible_target)
    if min_target < raw_min_target:
        print(
            "[Dirichlet][Warn] Requested minimum per-client samples is infeasible; "
            f"clamped from {raw_min_target} to {min_target}."
        )

    max_retry = max(1, int(max_retry))
    attempts = 0
    best_idx_batch = None
    best_min_size = -1

    while min_size < min_target and attempts < max_retry:
        attempts += 1
        idx_batch = [[] for _ in range(num_clients)]

        for k in range(num_classes):
            idx_k = np.where(labels == k)[0]
            rng.shuffle(idx_k)

            # Dirichlet alpha controls label skew; smaller values concentrate a class.
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))

            if balance:
                # Downweight clients that already exceed the average target size.
                proportions = np.array(
                    [
                        p * (len(idx_j) < num_samples / num_clients)
                        for p, idx_j in zip(proportions, idx_batch)
                    ]
                )
                prop_sum = proportions.sum()
                if prop_sum > 0:
                    proportions = proportions / prop_sum
                else:
                    proportions = np.repeat(1.0 / num_clients, num_clients)

            split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]

            idx_split = np.split(idx_k, split_points)

            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, idx_split)]

        min_size = min(len(idx_j) for idx_j in idx_batch)
        if min_size > best_min_size:
            best_min_size = min_size
            best_idx_batch = [idx_j.copy() for idx_j in idx_batch]

    if min_size < min_target:
        if best_idx_batch is not None:
            idx_batch = best_idx_batch
            min_size = best_min_size

        if min_target > 0:
            idx_dict = {i: np.array(idx_batch[i], dtype=np.int64) for i in range(num_clients)}
            idx_dict = _enforce_min_total_samples_per_client(
                idx_dict,
                min_total=min_target,
                rng=rng,
            )
            idx_batch = [idx_dict[i].tolist() for i in range(num_clients)]

    if balance:
        target = num_samples // num_clients
        # Trim oversized clients first; trimmed samples are redistributed to small clients.
        extras = []
        for i in range(num_clients):
            idxs = idx_batch[i]
            if len(idxs) > target:
                rng.shuffle(idxs)
                extras.extend(idxs[target:])
                idx_batch[i] = idxs[:target]

        rng.shuffle(extras)

        for i in range(num_clients):
            need = target - len(idx_batch[i])
            if need > 0:
                take = extras[:need]
                idx_batch[i] = idx_batch[i] + take
                extras = extras[need:]

        for i in range(num_clients):
            if not extras:
                break
            idx_batch[i] = idx_batch[i] + [extras.pop()]

    return {i: np.array(idx_batch[i], dtype=np.int64) for i in range(num_clients)}


def _enforce_min_total_samples_per_client(client_indices, min_total, rng):
    """Enforce a hard lower bound on total samples per client."""
    min_total = int(min_total)
    if min_total <= 0:
        return {k: np.asarray(v, dtype=np.int64) for k, v in client_indices.items()}

    client_ids = sorted(client_indices.keys())
    m = len(client_ids)

    buckets = {}
    total_samples = 0
    for cid in client_ids:
        arr = np.asarray(client_indices[cid], dtype=np.int64).copy()
        rng.shuffle(arr)
        buckets[cid] = arr.tolist()
        total_samples += len(arr)

    required = m * min_total
    if total_samples < required:
        raise ValueError(
            "Hard constraint infeasible: total samples "
            f"{total_samples} < num_clients * min_total ({m} * {min_total} = {required})."
        )

    deficits = [cid for cid in client_ids if len(buckets[cid]) < min_total]
    for cid in deficits:
        need = min_total - len(buckets[cid])
        while need > 0:
            # Always draw from the largest legal donor to preserve the lower bound globally.
            donor = None
            donor_size = -1
            for d in client_ids:
                size_d = len(buckets[d])
                if size_d > min_total and size_d > donor_size:
                    donor = d
                    donor_size = size_d

            if donor is None:
                raise RuntimeError(
                    "Failed to satisfy hard min_total constraint despite sufficient "
                    "global sample count."
                )

            movable = len(buckets[donor]) - min_total
            take = min(need, movable)
            moved = buckets[donor][-take:]
            buckets[donor] = buckets[donor][:-take]
            buckets[cid].extend(moved)
            need -= take

    return {cid: np.asarray(buckets[cid], dtype=np.int64) for cid in client_ids}


class ArrayDataset(Dataset):
    """PyTorch Dataset wrapper for array-backed vision data with optional transforms."""

    def __init__(self, data, labels, transform=None):
        """Initialize ArrayDataset with image data, labels, and optional transform."""
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        """Return the total number of samples in the dataset."""
        return len(self.labels)

    def __getitem__(self, idx):
        """Retrieve a single sample by index."""
        img = self.data[idx]
        label = int(self.labels[idx])
        if torch.is_tensor(img):
            img = img.numpy()
        if isinstance(img, np.ndarray):
            if img.ndim == 2:
                img = Image.fromarray(img.astype("uint8"), "L")
            else:
                img = Image.fromarray(img.astype("uint8"))
        if self.transform:
            img = self.transform(img)
        return img, label


def partition_digest(dataset, num_clients):
    """Return (sha256 hex, total samples) of the client -> train-index assignment."""
    digest = hashlib.sha256()
    total = 0
    train_split = dataset["split_dict"]["train"]
    for client_id in range(int(num_clients)):
        idx = np.sort(np.asarray(train_split.get(client_id, []), dtype=np.int64))
        total += int(idx.size)
        digest.update(f"{client_id}:".encode("ascii"))
        digest.update(np.ascontiguousarray(idx, dtype=np.int64).tobytes())
    return digest.hexdigest(), total


def _partition_train(cfg, client_train, server_test, min_total_samples_per_client):
    train_labels = client_train.labels
    expected = DATASETS[cfg.dataset][1:]
    if (len(train_labels), len(server_test)) != expected:
        raise ValueError(f"{cfg.dataset}: expected train/test sizes {expected}, "
                         f"got {len(train_labels)}/{len(server_test)}")
    partition = _resolve_partition(cfg)
    rng = np.random.default_rng(getattr(cfg, "seed", None))
    if partition == "iid":
        split_dict = _split_iid_indices(train_labels, cfg.m, rng)
    elif partition == "dir":
        alpha = float(getattr(cfg, "dir_alpha", getattr(cfg, "Diralpha", 0.1)))
        balance = bool(getattr(cfg, "balance", True))
        split_dict = _split_dirichlet_indices(
            train_labels, cfg.m, cfg.num_classes, alpha, rng, balance=balance
        )
    else:
        raise ValueError(f"Unsupported partition: {partition}. Supported partitions: iid, dir.")

    split_dict = _enforce_min_total_samples_per_client(
        split_dict,
        min_total=int(min_total_samples_per_client),
        rng=rng,
    )

    dataset = {
        "train": client_train,
        "test": server_test,
        "server_test": server_test,
        "split_dict": {"train": split_dict},
    }

    cfg.data_train = int(sum(len(v) for v in split_dict.values()))
    cfg.data_test = int(len(server_test))
    cfg.sample_weights = cal_sample_weights(cfg, dataset)
    return dataset


_CINIC_URL = "https://datashare.ed.ac.uk/server/api/core/bitstreams/e8e186cc-2688-48f1-aa5a-3fda1a43f8b6/content"
_CINIC_SHA256 = "31b095acf6d75e25a9e028bae82a07a0f94ff6b00671be2802d34ac4efa81a9e"
_CINIC_PER_CLASS = 9000
_CINIC_SPLITS = ("train", "valid", "test")
_CINIC_CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()


def _cinic_directory(root):
    """Reuse local splits or publish a complete extraction atomically."""
    import tarfile
    import tempfile

    root = Path(root)
    target = root / "CINIC-10"
    for directory in (target, root / "cinic10", root / "cinic-10", root):
        if all((directory / s).is_dir() for s in _CINIC_SPLITS):
            return directory
    if target.exists():
        raise ValueError(f"Incomplete CINIC-10 directory {target}. Expected train, valid and test.")

    root.mkdir(parents=True, exist_ok=True)
    archive = root / "CINIC-10.tar.gz"
    with tempfile.TemporaryDirectory(dir=root, prefix=".cinic-") as tmp:
        if not archive.exists():
            download = Path(tmp) / archive.name
            torch.hub.download_url_to_file(_CINIC_URL, str(download), hash_prefix=_CINIC_SHA256)
            download.replace(archive)
        else:
            digest = hashlib.sha256()
            with archive.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != _CINIC_SHA256:
                raise ValueError(f"Unexpected contents of {archive}. Check the dataset cache.")

        stage = Path(tmp) / "images"
        for split in _CINIC_SPLITS:
            for label in _CINIC_CLASSES:
                (stage / split / label).mkdir(parents=True)
        # Never extract links, metadata, or paths outside the expected class folders.
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                parts = Path(member.name).parts
                if (member.isfile() and len(parts) == 3 and parts[0] in _CINIC_SPLITS
                        and parts[1] in _CINIC_CLASSES and parts[2].endswith(".png")
                        and not parts[2].startswith(".")):
                    with tar.extractfile(member) as image:
                        stage.joinpath(*parts).write_bytes(image.read())
        try:
            stage.rename(target)
        except OSError:
            if not all((target / s).is_dir() for s in _CINIC_SPLITS):
                raise
    return target


def _load_cinic(root, train_transform, test_transform):
    directory = _cinic_directory(root)
    splits = []
    for split in _CINIC_SPLITS:
        transform = test_transform if split == "test" else train_transform
        data = datasets.ImageFolder(directory / split, transform=transform,
                                    is_valid_file=lambda p: p.lower().endswith(".png")
                                    and not Path(p).name.startswith("."))
        if data.classes != _CINIC_CLASSES or not np.all(np.bincount(data.targets) == _CINIC_PER_CLASS):
            raise ValueError(f"Expected 9,000 PNGs per CINIC-10 class in {directory / split}")
        splits.append(data)
    # Keep the same index order for the partition labels and lazy image reads.
    train = torch.utils.data.ConcatDataset(splits[:2])
    train.labels = np.concatenate([part.targets for part in splits[:2]])
    test = splits[2]
    test.labels = np.asarray(test.targets)
    return train, test


def init_dataset(cfg, min_total_samples_per_client=None):
    """Partition only official training data. Keep evaluation splits on the server."""
    root = _dataset_root(cfg)
    minimum = cfg.min_samples if min_total_samples_per_client is None else min_total_samples_per_client
    if cfg.dataset in TEXT_LENGTHS:
        train, test = _load_text(cfg, Path(root) / "text")
        return _partition_train(cfg, train, test, minimum)

    if cfg.dataset == "cifar10":
        source = datasets.CIFAR10
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    elif cfg.dataset == "cinic10":
        mean, std = (0.47889522, 0.47227842, 0.43047404), (0.24205776, 0.23828046, 0.25874835)
    elif cfg.dataset == "cifar100":
        source = datasets.CIFAR100
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    else:
        raise ValueError(f"Unknown dataset {cfg.dataset}")
    normalize = transforms.Normalize(mean, std)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    if cfg.dataset == "cinic10":
        cfg.dataset_source = "https://doi.org/10.7488/ds/2448"
        cfg.train_splits = ["train", "valid"]
        cfg.server_eval_split = "test"
        train, test = _load_cinic(root, train_transform, test_transform)
        return _partition_train(cfg, train, test, minimum)
    train = ArrayDataset(*_extract_arrays(source(root=root, train=True, download=True)),
                         transform=train_transform)
    test = ArrayDataset(*_extract_arrays(source(root=root, train=False, download=True)),
                        transform=test_transform)
    return _partition_train(cfg, train, test, minimum)


# Fixed source digests keep all runs on the same splits and WordPiece vocabulary.
_AG = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
_SST = "https://raw.githubusercontent.com/harvardnlp/sent-conv-torch/master/data/"
_GLUE_SST2 = "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/sst2/"
_OPENBOOK = "https://huggingface.co/datasets/allenai/openbookqa/resolve/main/"
_SUPERGLUE = "https://huggingface.co/datasets/aps/super_glue/resolve/main/"
_SNIPS = "https://cdn.jsdelivr.net/gh/monologg/JointBERT@master/data/snips/"
_EMOTION = "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/split/"
_TREC6 = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"
_SUBJ = "https://huggingface.co/datasets/SetFit/subj/resolve/main/"
_TEXT_FILES = {
    "snips/dev/label": (_SNIPS, "9c1dd041216f647bcfca838aaf1a48eb5781e4404256d31ff07cd38a5436c52f"),
    "snips/dev/seq.in": (_SNIPS, "64e0f6d8ad8aab3a3828164d7d53731a0993d3ca1aed437ceaca6d3d568d410e"),
    "snips/test/label": (_SNIPS, "37a26da3ad079bb41c42c85a3a8f827eb47efec4c5917ce5d08f4b2736e4f830"),
    "snips/test/seq.in": (_SNIPS, "c1e341173fcea2951a8ca371956a6f81c76de87b9583c62eb87edd6158fa3a7c"),
    "snips/train/label": (_SNIPS, "bfd7df6cf9dd76c5da5d8b61bc85f90386197bdd3d7510c1d324c051537b962f"),
    "snips/train/seq.in": (_SNIPS, "04ad1e3f2121d83c6478f9a4b17d2dbdc21d06d6127f73cb7af835ed733f9855"),
    "emotion/test-00000-of-00001.parquet": (_EMOTION, "6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b"),
    "emotion/train-00000-of-00001.parquet": (_EMOTION, "10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417"),
    "emotion/validation-00000-of-00001.parquet": (_EMOTION, "c70f0e660b5ebd1ea9a37d2a851f516f08a6d6477cdfc11be204e22a2f1102fd"),
    "trec6/TREC_10.label": (_TREC6, "033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e"),
    "trec6/train_5500.label": (_TREC6, "9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3"),
    "subj/test.jsonl": (_SUBJ, "d8fafc2b8d3a3b25f8db737915acece988421ee2d2461080f926ceab26ff96f6"),
    "subj/train.jsonl": (_SUBJ, "2bf604a266b0c8511313ecee1e833661eadb71174bf6f5c193bd6e5907694bf7"),
    "boolq/train-00000-of-00001.parquet": (_SUPERGLUE, "41e2ce07ac0d3bcd411bd4b6326bab2cff5fa67bacdbbcea74bb9e001ec635d3"),
    "boolq/validation-00000-of-00001.parquet": (_SUPERGLUE, "f46438b8cce048184552a2bfcdb8252eadb3a2602f0c22334caccd9b6ea547d6"),
    "main/validation-00000-of-00001.parquet": (_OPENBOOK, "35370b9cfee8c1ff325ccc74adc434d12c47ca0ac3244aa87f3fa77069285206"),
    "main/test-00000-of-00001.parquet": (_OPENBOOK, "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3"),
    "main/train-00000-of-00001.parquet": (_OPENBOOK, "98148f8a54e62eb862346a75192d5fb824d6cbb68f2f59aecd793d39ecb5cd8b"),
    "wic/train-00000-of-00001.parquet": (_SUPERGLUE, "d6d2231730f52800dba48219790ee9b76381bbba7c99ea76047081631877ec80"),
    "wic/validation-00000-of-00001.parquet": (_SUPERGLUE, "22cc5df62bf76c8ed47ea0c92b4bb1bce698984ac1c10493250365d3419ac6da"),
    "train-00000-of-00001.parquet": (_GLUE_SST2, "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229"),
    "validation-00000-of-00001.parquet": (_GLUE_SST2, "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b"),
    "tokenizer.json": ("https://huggingface.co/google-bert/bert-base-uncased/resolve/main/",
                       "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98"),
    "train.csv": (_AG, "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"),
    "test.csv": (_AG, "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699"),
    "stsa.fine.train": (_SST, "9b52b5f686ed438d4d0274c385369251b3d579b578fddd340ba8a9bae2ca4bee"),
    "stsa.fine.dev": (_SST, "b2f76c62b960f9fda5c6d751edb125abab4f878eb94a8754239b7f4af647f4c3"),
    "stsa.fine.test": (_SST, "0e2ebb450c231f7b3d67fc932066e7bb26ae7bad8c88488f45ed44ef02eb3c73"),
}


def _text_file(root, name):
    path = root / name
    prefix, digest = _TEXT_FILES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        # New tasks have separate cache directories even when upstream names coincide.
        remote = name.split("/", 1)[1] if name.partition("/")[0] in _SHORT_TEXT else name
        torch.hub.download_url_to_file(prefix + remote, str(path), hash_prefix=digest)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {path}. Check the dataset cache.")
    return path


def _text_examples(stream, name):
    if name == "agnews":
        for label, title, description in csv.reader(stream):
            yield title + " " + description, int(label) - 1
    elif name == "sst5":
        for line in stream:
            label, sentence = line.strip().split(" ", 1)
            yield sentence, int(label)
    else:
        raise ValueError(f"Unsupported text file format for {name}")


_SNIPS_INTENTS = ("AddToPlaylist", "BookRestaurant", "GetWeather", "PlayMusic",
                  "RateBook", "SearchCreativeWork", "SearchScreeningEvent")
_TREC_COARSE = ("ABBR", "ENTY", "DESC", "HUM", "LOC", "NUM")


def _short_examples(root, name, split):
    def source(filename):
        return _text_file(root, f"{name}/{filename}")

    if name == "snips":
        texts = source(f"{split}/seq.in").read_text(encoding="utf-8").splitlines()
        intents = source(f"{split}/label").read_text(encoding="utf-8").splitlines()
        for text, intent in zip(texts, intents, strict=True):
            yield text, _SNIPS_INTENTS.index(intent.strip())
    elif name == "emotion":
        import pyarrow.parquet as pq

        data = pq.read_table(source(f"{split}-00000-of-00001.parquet"), columns=["text", "label"])
        yield from zip(data["text"].to_pylist(), data["label"].to_pylist(), strict=True)
    elif name == "trec6":
        filename = {"train": "train_5500.label", "test": "TREC_10.label"}[split]
        with source(filename).open(encoding="latin-1") as stream:
            for line in stream:
                # Remove both coarse and fine labels before tokenization.
                tag, question = line.strip().split(maxsplit=1)
                yield question, _TREC_COARSE.index(tag.split(":")[0])
    elif name == "subj":
        with source(f"{split}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                yield row["text"], row["label"]
    else:
        raise ValueError(f"Unsupported short text dataset: {name}")


def _glue_sst2_examples(root, split):
    import pyarrow.parquet as pq

    path = _text_file(root, f"{split}-00000-of-00001.parquet")
    table = pq.read_table(path, columns=["sentence", "label"])
    for sentence, label in zip(table["sentence"].to_pylist(), table["label"].to_pylist()):
        if label not in (0, 1):
            raise ValueError(f"Invalid GLUE SST-2 label in {split}: {label}")
        yield sentence, label


class TextDataset(Dataset):
    def __init__(self, examples, tokenizer, limit):
        texts, labels = zip(*examples)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.tokens = []
        lengths = []
        for start in range(0, len(texts), 1024):
            for encoding in tokenizer.encode_batch(list(texts[start:start + 1024])):
                ids = encoding.ids
                lengths.append(len(ids))
                # Retain both special tokens even on truncated examples.
                self.tokens.append(torch.tensor(ids[:limit - 1] + [ids[-1]]
                                                if len(ids) > limit else ids, dtype=torch.long))
        self.stats = dict(mean=float(np.mean(lengths)), p95=float(np.percentile(lengths, 95)),
                          maximum=max(lengths), truncated=sum(n > limit for n in lengths))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.tokens[index], int(self.labels[index])


def _encode_task(row, name, tokenizer, limit):
    """Return sequences, one label and original lengths for a single example."""
    cls, sep = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def pair(first, second):
        return [cls] + first + [sep] + second + [sep]

    budget = limit - 3
    if name == "obqa":
        choices = row["choices"]
        labels = choices["label"]
        if len(labels) != 4 or len(set(labels)) != 4 or len(choices["text"]) != 4:
            raise ValueError("OpenBookQA requires four distinct option labels")
        label = labels.index(row["answerKey"])
        question = tokens(row["question_stem"])
        options = [tokens(text) for text in choices["text"]]
        lengths = [len(question) + len(option) + 3 for option in options]
        # Use the same question prefix for all four candidates.
        keep = min(len(question), max(1, budget - max(map(len, options))))
        return [pair(question[:keep], o[:budget - keep]) for o in options], label, lengths

    label = row["label"]
    if label not in (0, 1):
        raise ValueError(f"Missing or invalid {name} label: {label}")
    if name == "boolq":
        question, passage = tokens(row["question"]), tokens(row["passage"])
        length = len(question) + len(passage) + 3
        question = question[:budget - 1]
        return pair(question, passage[:budget - len(question)]), label, [length]

    # WiC offsets refer to the original Unicode strings, before WordPiece.
    if name != "wic":
        raise ValueError(name)
    spans = []
    for i in ("1", "2"):
        sentence = row["sentence" + i]
        start, end = row["start" + i], row["end" + i]
        if not 0 <= start < end <= len(sentence):
            raise ValueError("Invalid WiC target span")
        target = tokens(sentence[start:end])
        if not target:
            raise ValueError("Empty WiC target")
        spans.append((tokens(sentence[:start]), target, tokens(sentence[end:])))
    remaining = budget - 4 - sum(len(target) for _, target, _ in spans)
    if remaining < 0:
        raise ValueError("Increase --max_length to preserve both WiC target words")
    lengths = [len(left) + len(right) for left, _, right in spans]
    size = min(lengths[0], max(remaining // 2, remaining - lengths[1]))
    marked = []
    for (left, target, right), n in zip(spans, (size, remaining - size)):
        before = min(len(left), max(n // 2, n - len(right)))
        marked.append(left[len(left) - before:] + [tokenizer.token_to_id("[unused0]")]
                      + target + [tokenizer.token_to_id("[unused1]")] + right[:n - before])
    return pair(*marked), label, [limit - remaining + sum(lengths)]


class TaskDataset(TextDataset):
    def __init__(self, paths, name, tokenizer, limit):
        import pyarrow.parquet as pq

        self.tokens, labels, lengths = [], [], []
        batches = (batch for path in paths for batch in pq.ParquetFile(path).iter_batches(batch_size=512))
        for batch in batches:
            for row in batch.to_pylist():
                ids, label, sizes = _encode_task(row, name, tokenizer, limit)
                if name == "obqa":
                    self.tokens.append(tuple(torch.tensor(seq, dtype=torch.long) for seq in ids))
                else:
                    self.tokens.append(torch.tensor(ids, dtype=torch.long))
                labels.append(label)
                lengths.extend(sizes)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.stats = dict(mean=float(np.mean(lengths)), p95=float(np.percentile(lengths, 95)),
                          maximum=max(lengths), truncated=sum(n > limit for n in lengths))


def _pad_text(batch):
    tokens, labels = zip(*batch)
    if isinstance(tokens[0], tuple):
        # Keep the outer batch indexed by question, including for E7's loss scaling.
        flat = [seq for options in tokens for seq in options]
        padded = nn.utils.rnn.pad_sequence(flat, batch_first=True, padding_value=0)
        return padded.reshape(len(batch), 4, -1), torch.tensor(labels)
    return nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=0), torch.tensor(labels)


def _load_text(cfg, root):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(_text_file(root, "tokenizer.json")))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if tokenizer.token_to_id("[PAD]") != 0 or tokenizer.get_vocab_size() != cfg.vocab_size:
        raise ValueError("Expected the bert-base-uncased vocabulary with PAD=0")
    cfg.tokenizer = "google-bert/bert-base-uncased"

    if cfg.dataset in _SHORT_TEXT:
        cfg.dataset_source, splits = _SHORT_TEXT[cfg.dataset]
        cfg.train_splits = list(splits)
        cfg.server_eval_split = "test"

        def records(parts):
            for split in parts:
                for text, label in _short_examples(root, cfg.dataset, split):
                    if not text.strip() or not 0 <= label < cfg.num_classes:
                        raise ValueError(f"Invalid {cfg.dataset} example in {split}")
                    yield text, label

        train = TextDataset(records(splits), tokenizer, cfg.max_length)
        test = TextDataset(records(["test"]), tokenizer, cfg.max_length)
        cfg.length_stats = {"train": train.stats, "test": test.stats}
        return train, test

    if cfg.dataset in ("obqa", "wic", "boolq"):
        obqa = cfg.dataset == "obqa"
        folder = "main" if obqa else cfg.dataset
        cfg.dataset_source = "allenai/openbookqa/main" if obqa else f"aps/super_glue/{folder}"
        cfg.server_eval_split = "test" if obqa else "validation"

        cfg.train_splits = ["train", "validation"] if obqa else ["train"]

        def load_splits(splits):
            paths = [_text_file(root, f"{folder}/{split}-00000-of-00001.parquet")
                     for split in splits]
            return TaskDataset(paths, cfg.dataset, tokenizer, cfg.max_length)

        train = load_splits(cfg.train_splits)
        evaluation = load_splits([cfg.server_eval_split])
        cfg.length_stats = {"train": train.stats, cfg.server_eval_split: evaluation.stats}
        return train, evaluation

    if cfg.dataset == "sst2":
        cfg.dataset_source = "nyu-mll/glue/sst2"
        cfg.server_eval_split = "validation"
        train = TextDataset(_glue_sst2_examples(root, "train"), tokenizer, cfg.max_length)
        evaluation = TextDataset(_glue_sst2_examples(root, "validation"), tokenizer, cfg.max_length)
        cfg.length_stats = {"train": train.stats, "validation": evaluation.stats}
        return train, evaluation

    def examples(split):
        filename = f"{split}.csv" if cfg.dataset == "agnews" else f"stsa.fine.{split}"
        with _text_file(root, filename).open(encoding="utf-8", newline="") as stream:
            yield from _text_examples(stream, cfg.dataset)

    def training_examples():
        yield from examples("train")
        if cfg.dataset == "sst5":
            yield from examples("dev")

    if cfg.dataset == "sst5":
        cfg.train_splits = ["train", "dev"]
        cfg.server_eval_split = "test"
    train = TextDataset(training_examples(), tokenizer, cfg.max_length)
    test = TextDataset(examples("test"), tokenizer, cfg.max_length)
    cfg.length_stats = {"train": train.stats, "test": test.stats}
    return train, test


class DatasetSplit(Dataset):
    """Lightweight Dataset view exposing only samples belonging to a specific client."""

    def __init__(self, dataset, client_i, split="train"):
        """Initialize a client-specific dataset view."""
        client_i = int(client_i)
        split_dict = dataset.get("split_dict", {})
        self.dataset = dataset.get(split, dataset.get("train"))
        if isinstance(split_dict, dict) and split in split_dict:
            indices = split_dict[split].get(client_i, [])
        else:
            indices = split_dict.get(client_i, [])
        self.indices_i = list(indices)

    def __len__(self):
        """Return the number of samples belonging to this client."""
        return len(self.indices_i)

    def __getitem__(self, index):
        """Retrieve a sample by local index."""
        data_index = self.indices_i[index]
        data, label = self.dataset[data_index]
        return data, label


def cal_sample_weights(cfg, dataset):
    """Calculate normalized per-client sample ratios (generic client weights)."""
    train_dict = dataset["split_dict"]["train"]
    total = sum(len(v) for v in train_dict.values())
    return [(len(train_dict.get(i, [])) / total if total > 0 else 0.0) for i in range(cfg.m)]


# ============================================================================
# 4. 模型定义（原 fed/nets.py）
# ============================================================================


class DenseFFN(nn.Module):
    """Two-layer GELU feed-forward network used as a dense FFN and as an expert."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MoEFFN(nn.Module):
    """Top-k mixture-of-experts feed-forward layer with no capacity limit."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        *, switch_dropout=None,
    ) -> None:
        super().__init__()
        if not 0 < top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts].")
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.switch = switch_dropout is not None
        self.router = nn.Linear(dim, num_experts, bias=not self.switch)
        self.experts = nn.ModuleList(
            SwitchFFN(dim, hidden_dim, switch_dropout) if self.switch else DenseFFN(dim, hidden_dim)
            for _ in range(num_experts)
        )
        self.skip_route_gradient = False
        # Diagnostics filled in by forward(); not part of the parameter set.
        self.route_observer = None
        self.packed_cls = None
        self.route_mode = "all"
        self.route_pairs = None
        self.route_mass = None  # Optional local statistic, never a model buffer.
        self.last_token_count = 0
        self.last_dispatch_count = 0
        # Per-expert dispatch counters for the activation-frequency rho variant.
        # They are only accumulated while ``collect_dispatch_counts`` is True, so
        # the default path performs no extra bookkeeping beyond a bool check.
        self.collect_dispatch_counts = False
        self.expert_dispatch_counts = [0] * self.num_experts

    def reset_dispatch_counts(self) -> None:
        """Clear the per-expert dispatch counters."""
        for expert_id in range(self.num_experts):
            self.expert_dispatch_counts[expert_id] = 0

    def forward(self, x: torch.Tensor, *, aux=None) -> torch.Tensor:
        batch, num_tokens, _ = x.shape
        if self.switch:
            with torch.autocast(device_type=x.device.type, enabled=False):
                logits = self.router(x.float())
        else:
            logits = self.router(x)
        # Routing probabilities are computed in FP32 regardless of model dtype.
        probs = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
        topk_prob, topk_idx = torch.topk(probs, self.top_k, dim=-1)

        if self.route_observer is not None:
            self.route_observer(topk_idx, topk_prob.detach())
        if aux is not None:
            # Packed valid tokens only. The discrete fraction has no gradient.
            counts = probs.new_zeros(self.num_experts)
            counts.scatter_add_(0, topk_idx.flatten(), torch.ones_like(topk_prob.flatten()))
            fraction = counts / max(topk_idx.numel(), 1)
            aux.append(self.num_experts * (fraction * probs.mean(dim=(0, 1))).sum())
        if self.route_pairs is not None and self.top_k == 2:
            pair = topk_idx.reshape(-1, 2)
            self.route_pairs.index_put_(
                (pair[:, 0], pair[:, 1]), self.route_pairs.new_ones(len(pair)), accumulate=True
            )
        out = x.new_zeros(x.shape)
        dispatched = 0
        for expert_id in range(self.num_experts):
            selected = topk_idx == expert_id  # [B, N, K]
            token_mask = selected.any(dim=-1)  # [B, N]
            if not bool(token_mask.any()):
                continue
            b_idx, n_idx = token_mask.nonzero(as_tuple=True)
            # Raw softmax probability of this expert for the routed tokens.
            weights = (topk_prob * selected.to(topk_prob.dtype)).sum(dim=-1)[b_idx, n_idx]
            if self.route_mass is not None and self.route_mode != "gradient":
                mass = weights.detach()
                if self.route_mode == "cls":
                    # Text tokens are packed into a single sequence before dispatch.
                    mask = self.packed_cls[n_idx] if self.packed_cls is not None else n_idx.eq(0)
                    mass = mass[mask]
                self.route_mass[expert_id].add_(mass.sum(dtype=torch.float32))
            tokens = x[b_idx, n_idx]
            expert_out = self.experts[expert_id](tokens) * weights.unsqueeze(-1)
            out = out.index_put((b_idx, n_idx), expert_out, accumulate=True)
            dispatched += int(tokens.shape[0])
            if self.collect_dispatch_counts:
                self.expert_dispatch_counts[expert_id] += int(tokens.shape[0])

        if self.route_mode == "gradient" and out.requires_grad:
            gates = topk_prob.detach().float()

            def collect_gradient(grad):
                if self.skip_route_gradient:
                    return
                # Undo the mean over examples, including a smaller final batch.
                strength = grad.detach().float().norm(dim=-1) * self.route_batch_size
                contribution = gates * strength.unsqueeze(-1)
                self.route_mass.scatter_add_(0, topk_idx.flatten(), contribution.flatten())

            out.register_hook(collect_gradient)
        self.last_token_count = int(batch * num_tokens)
        self.last_dispatch_count = dispatched
        return out


class Block(nn.Module):
    """Pre-LN transformer block with either a dense FFN or a MoE FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden: int,
        use_moe: bool,
        num_experts: int,
        top_k: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        if use_moe:
            self.ffn = MoEFFN(dim, mlp_hidden, num_experts=num_experts, top_k=top_k)
        else:
            self.ffn = DenseFFN(dim, mlp_hidden)

    def forward(self, x: torch.Tensor, padding_mask=None) -> torch.Tensor:
        h = self.norm1(x)
        if padding_mask is not None:
            attn_out, _ = self.attn(h, h, h, key_padding_mask=padding_mask, need_weights=False)
            x = x + attn_out
            # Pack valid tokens before routing, so padding never reaches an expert.
            valid = ~padding_mask
            tokens = self.norm2(x[valid]).unsqueeze(0)
            update = torch.zeros_like(x)
            if isinstance(self.ffn, MoEFFN) and self.ffn.route_mode == "cls":
                self.ffn.packed_cls = valid.nonzero(as_tuple=True)[1].eq(0)
            update[valid] = self.ffn(tokens).squeeze(0)
            return x + update

        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class SwitchViT(nn.Module):
    """CIFAR Switch Transformer (ViT backbone with configurable top-k MoE blocks)."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.ignore_head = bool(getattr(cfg, "ignore_head", False))

        img_size = int(getattr(cfg, "input_size", 32))
        patch_size = int(getattr(cfg, "patch_size", 4))
        in_chans = int(getattr(cfg, "in_chans", 3))
        dim = int(getattr(cfg, "dim", DEFAULT_CONFIG["dim"]))
        depth = int(getattr(cfg, "depth", 6))
        num_heads = int(getattr(cfg, "num_heads", 4))
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("dim and num_heads must be positive, with dim divisible by num_heads")
        mlp_ratio = float(getattr(cfg, "mlp_ratio", 4.0))
        num_experts = int(getattr(cfg, "num_experts", DEFAULT_CONFIG["num_experts"]))
        top_k = int(getattr(cfg, "top_k", DEFAULT_CONFIG["top_k"]))
        num_classes = int(cfg.num_classes)
        # Blocks 2, 4, 6 (1-indexed) are MoE layers: indices 1, 3, 5.
        moe_layers = tuple(int(i) for i in getattr(cfg, "moe_layers", (1, 3, 5)))

        if img_size % patch_size != 0:
            raise ValueError("img_size must be divisible by patch_size.")
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        mlp_hidden = int(dim * mlp_ratio)

        self.patch_embed = nn.Conv2d(
            in_chans, dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim))

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_hidden=mlp_hidden,
                    use_moe=layer_id in moe_layers,
                    num_experts=num_experts,
                    top_k=top_k,
                )
                for layer_id in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        self.apply(_init_module)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, dim]
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # [B, num_patches + 1, dim]
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x[:, 0])

    def moe_layers(self) -> List[MoEFFN]:
        """Return every MoE FFN module in layer order."""
        return [m for m in self.modules() if isinstance(m, MoEFFN)]


class SwitchFFN(nn.Module):
    """Bias-free T5-style FFN, also used for each individual expert."""

    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc2(self.dropout(torch.relu(self.fc1(x))))


def relative_buckets(length, device):
    """32 bidirectional T5 buckets, exact at small distances, capped at 128."""
    index = torch.arange(length, device=device)
    offset = index[None, :] - index[:, None]
    distance = offset.abs()
    far = 8 + (2 * torch.log2(distance.clamp_min(8).float() / 8)).long()
    return (offset > 0).long() * 16 + torch.where(distance < 8, distance, far.clamp_max(15))


class SwitchEncoderBlock(nn.Module):
    def __init__(self, cfg, sparse):
        super().__init__()
        dim, hidden = cfg.dim, int(cfg.dim * cfg.mlp_ratio)
        self.heads = cfg.num_heads
        self.attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)
        self.attention_dropout = cfg.attention_dropout
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        if sparse:
            self.ffn = MoEFFN(dim, hidden, cfg.num_experts, 1, switch_dropout=cfg.dropout)
        else:
            self.ffn = SwitchFFN(dim, hidden, cfg.dropout)

    def forward(self, x, bias, valid, aux):
        b, n, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.attention_dropout if self.training else 0.)
        x = x + self.dropout(self.proj(y.transpose(1, 2).reshape(b, n, d)))
        y = self.ffn_norm(x)
        if isinstance(self.ffn, MoEFFN):
            if valid is None:
                # Keep the image batch axis for per-example routing statistics.
                y = self.ffn(y, aux=aux)
            else:
                packed = self.ffn(y[valid].unsqueeze(0), aux=aux)
                y = torch.zeros_like(y)
                y[valid] = packed.squeeze(0)
        else:
            y = self.ffn(y)
        return x + self.dropout(y)


class _Small8Encoder(nn.Module):
    """Shared Switch blocks and initialization after modality-specific embedding."""

    def _init_encoder(self, cfg, outputs):
        dim = cfg.dim
        self.relative_bias = nn.Embedding(32, cfg.num_heads)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(SwitchEncoderBlock(cfg, i in cfg.moe_layers)
                                    for i in range(cfg.depth))
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, outputs)
        nn.init.normal_(self.relative_bias.weight, std=dim ** -0.5)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=layer.in_features ** -0.5)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def moe_layers(self):
        return [m for m in self.modules() if isinstance(m, MoEFFN)]


class SwitchViTSmall8(_Small8Encoder):
    """Encode patches in raster order with the same relative bias as text."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.patch_size <= 0 or cfg.input_size % cfg.patch_size:
            raise ValueError("input_size must be divisible by a positive patch_size")
        self.patch_embed = nn.Conv2d(cfg.in_chans, cfg.dim, cfg.patch_size, stride=cfg.patch_size)
        self._init_encoder(cfg, cfg.num_classes)

    def forward(self, images, *, return_aux=False):
        x = self.dropout(self.patch_embed(images).flatten(2).transpose(1, 2))
        buckets = relative_buckets(x.size(1), x.device)
        bias = self.relative_bias(buckets).permute(2, 0, 1).unsqueeze(0)
        aux = [] if return_aux else None
        for block in self.blocks:
            x = block(x, bias, None, aux)
        logits = self.head(self.dropout(self.norm(x).mean(dim=1)))
        return (logits, torch.stack(aux)) if return_aux else logits


class SwitchSmall8(_Small8Encoder):
    """Randomly initialized encoder for classification and shared choice scoring."""

    def __init__(self, cfg):
        super().__init__()
        dim, width = cfg.dim, cfg.embedding_dim
        self.multiple_choice = cfg.dataset == "obqa"
        self.embedding = nn.Embedding(cfg.vocab_size, width, padding_idx=0)
        self.embedding_proj = nn.Linear(width, dim, bias=False) if width != dim else nn.Identity()
        self._init_encoder(cfg, 1 if self.multiple_choice else cfg.num_classes)

    def forward(self, ids, *, return_aux=False):
        if self.multiple_choice:
            if ids.ndim != 3 or ids.size(1) != 4:
                raise ValueError("Expected OpenBookQA inputs of shape [questions, 4, tokens]")
            ids = ids.flatten(0, 1)
        valid = ids.ne(0)
        x = self.dropout(self.embedding_proj(self.embedding(ids)))
        buckets = relative_buckets(ids.size(1), ids.device)
        bias = self.relative_bias(buckets).permute(2, 0, 1).unsqueeze(0)
        bias = bias.masked_fill(~valid[:, None, None, :], float("-inf"))
        aux = [] if return_aux else None
        for block in self.blocks:
            x = block(x, bias, valid, aux)
        pooled = (self.norm(x) * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        logits = self.head(self.dropout(pooled))
        if self.multiple_choice:
            logits = logits.reshape(-1, 4)
        return (logits, torch.stack(aux)) if return_aux else logits


def backward_local(task, balance, layers):
    """Only task gradients contribute to E7 statistics. Both losses train the model."""
    if balance is None:
        task.backward()
    elif not any(layer.route_mode == "gradient" for layer in layers):
        (task + balance).backward()
    else:
        task.backward(retain_graph=True)
        for layer in layers:
            layer.skip_route_gradient = True
        try:
            balance.backward()
        finally:
            for layer in layers:
                layer.skip_route_gradient = False


def _init_module(module: nn.Module) -> None:
    """Apply the specified initialisation, skipping nn.MultiheadAttention."""
    if isinstance(module, nn.MultiheadAttention):
        # The attention input/output projections keep PyTorch's default init.
        return
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        return
    if isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
        return
    for child in module.children():
        _init_module(child)


def build_switch_vit(cfg) -> SwitchViT:
    """Build the SwitchViT model described by ``cfg``."""
    return SwitchViT(cfg)


def init_model(cfg, requires_grad=True):
    """Initialize the configured model and attach the loss / result directory."""
    model_name = str(cfg.model).lower()
    if model_name in {"switch_vit", "switchvit"}:
        model = build_switch_vit(cfg)
    elif model_name == "switch_vit_small8":
        model = SwitchViTSmall8(cfg)
    elif model_name == "switch_transformer":
        if getattr(cfg, "text_arch", "small8") != "small8":
            raise ValueError("Only text_arch=small8 is supported")
        model = SwitchSmall8(cfg)
    else:
        raise ValueError(f"Invalid model: {cfg.model}")

    model.loss = get_loss_func(cfg)
    cfg.dir_res = create_folder(cfg)
    get_logger(cfg.dir_res)

    model.requires_grad_(requires_grad)
    return model.to(cfg.device)


def get_loss_func(cfg):
    """Return the classification loss used for local training."""
    if getattr(cfg, "loss", "cn") != "cn":
        raise ValueError("Only cross-entropy loss ('cn') is supported.")
    return nn.CrossEntropyLoss()


# ============================================================================
# 5. 客户端本地训练（原 fed/client.py）
# ============================================================================

# rho sources accepted by CRAFT. "sample_count" is the original train-image
# weighting; "activation_count" weights each expert group by the number of
# tokens that client actually dispatched to that layer/expert; "uniform" gives
# every selected client the same alignment target 1/K.
# The "*_unnorm" variants keep global-share target values (each value < 1):
#   sample_count_unnorm     : n_i / total train samples of all clients
#   activation_count_unnorm : client-expert tokens / all-expert tokens of that
#                             MoE layer over selected clients
#   uniform_unnorm          : 1 / total number of clients m
# and the projection solver does not renormalize them after filtering zero-update clients.
EXPERT_RHO_MODES = (
    "sample_count",
    "activation_count",
    "uniform",
    "sample_count_unnorm",
    "activation_count_unnorm",
    "uniform_unnorm",
    "sample_activation_count",
    "sample_activation_count_normalized",
)
# Modes for which the projection solver uses rho as-is (no renormalization
# after filtering zero-update clients).
UNNORMALIZED_RHO_MODES = (
    "sample_count_unnorm",
    "activation_count_unnorm",
    "uniform_unnorm",
    "sample_activation_count",
)
TOKEN_COUNT_RHO_MODES = (
    "activation_count",
    "activation_count_unnorm",
    "sample_activation_count",
    "sample_activation_count_normalized",
)

def resolve_expert_rho_mode(cfg):
    """Return the validated expert CRAFT rho source for ``cfg``."""
    mode = str(getattr(cfg, "expert_rho_mode", "sample_count") or "sample_count").lower()
    if mode not in EXPERT_RHO_MODES:
        raise ValueError(
            f"Unsupported expert_rho_mode: {mode}. Supported: {EXPERT_RHO_MODES}."
        )
    return mode


def needs_activation_counts(cfg):
    """Return True when the round needs per-expert token dispatch counts.

    ``log_expert_dispatch`` (on by default) records the counts for every
    algorithm, so an ``expert_fedavg`` run also gets its routing statistics.
    Token-based rho modes also require counts. Other algorithms may set
    ``requires_activation_counts = True`` on their aggregator class.
    """
    if bool(getattr(cfg, "log_expert_dispatch", True)):
        return True
    if bool(getattr(cfg, "algorithm_needs_activation_counts", False)):
        return True
    return resolve_expert_rho_mode(cfg) in TOKEN_COUNT_RHO_MODES


def enable_dispatch_counting(model, enabled):
    """Toggle per-expert dispatch counting on every MoE layer of ``model``."""
    for module in model.moe_layers():
        module.collect_dispatch_counts = bool(enabled)
        if enabled:
            module.reset_dispatch_counts()


def collect_layer_token_counts(model):
    """Return ``{block_index: [count per expert]}`` for the last local training.

    Block indices are the ones used in the state-dict names
    (``blocks.<idx>.ffn.experts.<expert>.fc1``), so they can be matched against
    the expert CRAFT group keys directly.
    """
    counts = {}
    for name, module in model.named_modules():
        if not isinstance(module, MoEFFN):
            continue
        parts = name.split(".")
        if len(parts) < 2 or parts[0] != "blocks":
            raise ValueError(f"Unexpected MoE module path: {name}")
        counts[int(parts[1])] = list(module.expert_dispatch_counts)
    return counts


class Clients:
    """Encapsulates all client-side responsibilities for federated learning."""

    def __init__(self, cfg, dataset):
        """Initialize the Clients object with configuration and shared resources."""
        self.cfg = cfg
        self.device = cfg.device
        self.datasets = dataset
        self.local_policy = None

    def local_update(self, model_server, selected_clients, round_t):
        """Run local training for each selected client and collect their updates."""
        selected_clients = [int(i) for i in selected_clients]
        res_clients = {"models": {}, "client_train_metrics": {}}
        # Activation-frequency rho and the dispatch tables need the per-round
        # token counts; the counting path stays off for the sample-count baseline.
        collect_activation = needs_activation_counts(self.cfg)
        if collect_activation:
            res_clients["expert_token_counts"] = {}

        collect_mass = getattr(self.cfg, "collect_route_mass", False)
        if collect_mass:
            res_clients["expert_route_mass"] = {}

        collect_pairs = getattr(self.cfg, "collect_route_pairs", False)
        if collect_pairs:
            res_clients["expert_pairs"] = {}
        policy = self.local_policy
        if policy is not None:
            policy.prepare_round(model_server)
        # Local training for each selected client.
        for client_i in selected_clients:
            model_i = copy.deepcopy(model_server).train()
            if policy is not None:
                policy.begin_client(model_i)
            if collect_activation:
                enable_dispatch_counting(model_i, True)
            if collect_mass:
                for layer in model_i.moe_layers():
                    layer.route_mass = torch.zeros(layer.num_experts, device=self.device)
                    mode = getattr(self.cfg, "route_mode", "all")
                    if mode == "gradient" or (mode == "cls" and layer is model_i.blocks[-1].ffn):
                        layer.route_mode = mode
                    if collect_pairs:
                        layer.route_pairs = torch.zeros(layer.num_experts, layer.num_experts,
                                                        device=self.device, dtype=torch.long)
            dataset_i = DatasetSplit(self.datasets, client_i)
            data_loader = init_data_loader(self.cfg, dataset_i)
            optimizer = init_optimizer(self.cfg, model_i, round_t)
            # All selected clients share the same learning rate for this round.
            res_clients["lr"] = float(optimizer.param_groups[0]["lr"])
            train_loss_sum = torch.zeros((), device=self.device)
            train_correct = torch.zeros((), device=self.device, dtype=torch.long)
            train_seen = 0
            use_aux = isinstance(model_i, _Small8Encoder) and self.cfg.aux_loss_coef > 0
            layers = model_i.moe_layers() if use_aux else ()
            if use_aux:
                aux_sum = torch.zeros(len(layers), device=self.device)
            for _ in range(int(self.cfg.E)):  # Number of local epochs.
                for batch in data_loader:
                    data, labels = move_batch_to_device(batch, self.device)
                    model_i.zero_grad()
                    if policy is not None:
                        policy.begin_batch(data, labels)
                    if getattr(self.cfg, "route_mode", "all") == "gradient":
                        for layer in model_i.moe_layers():
                            layer.route_batch_size = labels.shape[0]
                    balance = None
                    if use_aux:
                        pred, per_layer = model_i(data, return_aux=True)
                        balance = self.cfg.aux_loss_coef * per_layer.mean()
                        aux_sum += per_layer.detach() * labels.size(0)
                    else:
                        pred = model_i(data)
                    loss = model_i.loss(pred, labels)
                    if policy is not None:
                        loss = loss + policy.penalty(model_i, model_server)
                    with torch.no_grad():
                        batch_n = int(labels.shape[0])
                        train_loss_sum += loss.detach() * batch_n
                        train_correct += (pred.argmax(dim=1) == labels).sum()
                        train_seen += batch_n
                    backward_local(loss, balance, layers)
                    optimizer.step()
            if collect_activation:
                # Counts are per-round statistics: they are reported next to the
                # upload and never enter the state dict or a checkpoint.
                res_clients["expert_token_counts"][client_i] = collect_layer_token_counts(model_i)
                enable_dispatch_counting(model_i, False)
            if collect_mass:
                res_clients["expert_route_mass"][client_i] = {
                    i: block.ffn.route_mass.tolist() for i, block in enumerate(model_i.blocks)
                    if isinstance(block.ffn, MoEFFN)
                }
            if collect_pairs:
                res_clients["expert_pairs"][client_i] = {
                    i: (block.ffn.route_pairs + block.ffn.route_pairs.T).cpu()
                    for i, block in enumerate(model_i.blocks) if isinstance(block.ffn, MoEFFN)
                }
            if policy is not None:
                policy.finish_client(model_i, client_i, res_clients)
            res_clients["models"][client_i] = model_i.state_dict()
            if train_seen > 0:
                res_clients["client_train_metrics"][client_i] = {
                    "train_loss": float(train_loss_sum.item()) / train_seen,
                    "train_acc": 100.0 * float(train_correct.item()) / train_seen,
                    "num_samples": int(train_seen),
                }
                if use_aux:
                    metrics = res_clients["client_train_metrics"][client_i]
                    metrics["train_task_loss"] = metrics["train_loss"]
                    metrics["train_aux_loss"] = self.cfg.aux_loss_coef * aux_sum.mean().item() / train_seen
                    metrics["train_loss"] += metrics["train_aux_loss"]
                    metrics["aux_by_layer"] = dict(zip(sorted(self.cfg.moe_layers),
                                                        (aux_sum / train_seen).tolist()))
        res_clients["selected_clients"] = selected_clients
        return res_clients


def init_optimizer(cfg, model, t):
    """Initialize the optimizer for local client training.

    ``momentum`` and ``weight_decay`` default to 0, so configurations that do not
    set them keep the original plain-SGD behaviour.
    """
    lr = resolve_round_lr(cfg, t)
    momentum = float(getattr(cfg, "momentum", 0.0) or 0.0)
    weight_decay = float(getattr(cfg, "weight_decay", 0.0) or 0.0)
    if getattr(cfg, "optimizer", "sgd") == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if momentum or weight_decay:
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    return torch.optim.SGD(model.parameters(), lr=lr)


def init_data_loader(cfg, dataset_i, shuffle=True):
    """Initialize a DataLoader for local client training."""
    return DataLoader(dataset_i, batch_size=cfg.bs or len(dataset_i), shuffle=shuffle,
                      collate_fn=_pad_text if cfg.dataset in TEXT_LENGTHS else None)


def resolve_round_lr(cfg, t):
    """Compute the learning rate for a specific communication round.

    ``lr_schedule`` selects the policy and defaults to ``exp`` (the historical
    per-round geometric decay driven by ``lr_decay``). ``cosine`` anneals from
    ``lr`` at round 0 down to ``lr_min`` at round ``T``.
    """
    schedule = str(getattr(cfg, "lr_schedule", "exp") or "exp").lower()
    if schedule == "cosine":
        total = float(cfg.T) if float(cfg.T) > 0 else 1.0
        step = min(max(float(t), 0.0), total)
        lr_min = float(getattr(cfg, "lr_min", 0.0) or 0.0)
        factor = 0.5 * (1.0 + np.cos(np.pi * step / total))
        return lr_min + (float(cfg.lr) - lr_min) * factor
    if cfg.lr_decay:
        decay_base = float(cfg.lr_decay)
        decay_step = max(int(t) - 1, 0)
        return cfg.lr * np.power(decay_base, decay_step)
    return cfg.lr


# ============================================================================
# 6. 每轮专家 token 派发日志（原 fed/expert_dispatch_log.py）
# ============================================================================

GLOBAL_COLUMNS = [
    "round",
    "block",
    "expert",
    "tokens",
    "block_tokens",
    "share",
    "active_clients",
    "clients_using",
    "top1_client",
    "top1_share",
    "per_client_mean",
    "per_client_std",
    "per_client_min",
    "per_client_max",
]

CLIENT_COLUMNS = [
    "round",
    "client",
    "sample_count",
    "block",
    "expert",
    "tokens",
    "client_block_tokens",
    "freq_in_client",
    "tokens_per_sample",
]


def dispatch_logging_enabled(cfg) -> bool:
    """Return True when the per-round dispatch tables should be written."""
    return bool(getattr(cfg, "log_expert_dispatch", True))


class DispatchLogger:
    """Log one per-round line of pooled per-expert token dispatch counts."""

    def __init__(self, cfg, log, dataset):
        self.cfg = cfg
        self.log = log
        self.enabled = dispatch_logging_enabled(cfg)
        self.rounds_written = 0

    def record(self, round_t: int, res_clients) -> Optional[List[int]]:
        """Write this round's dispatch log line; return pooled counts of the first block."""
        if not self.enabled:
            return None
        counts = res_clients.get("expert_token_counts") or {}
        if not counts:
            return None

        # client_id -> {block: np.ndarray(num_experts)}
        per_client: Dict[int, Dict[int, np.ndarray]] = {}
        for client_id, layer_counts in counts.items():
            if not layer_counts:
                continue
            per_client[int(client_id)] = {
                int(block): np.asarray(values, dtype=np.int64) for block, values in layer_counts.items()
            }
        if not per_client:
            return None

        blocks = sorted({block for layers in per_client.values() for block in layers})
        if not blocks:
            return None
        num_experts = max(len(layers[b]) for layers in per_client.values() for b in layers)
        active_clients = [int(c) for c in res_clients.get("selected_clients", [])] or sorted(per_client)

        log_parts = []
        block1_counts = None
        for block in blocks:
            matrix = np.zeros((len(active_clients), num_experts), dtype=np.int64)
            for row_index, client_id in enumerate(active_clients):
                vector = per_client.get(client_id, {}).get(block)
                if vector is not None:
                    width = min(len(vector), num_experts)
                    matrix[row_index, :width] = vector[:width]
            pooled = matrix.sum(axis=0)
            if block1_counts is None and block == blocks[0]:
                block1_counts = [int(v) for v in pooled]
            log_parts.append(
                f"b{block}[" + " ".join(f"{int(v):>7d}" for v in pooled) + "]"
            )

        self.rounds_written += 1
        self.log.info(
            f"[dispatch] round {int(round_t):>4d} | "
            + " | ".join(log_parts)
            + f" | active {len(active_clients)}"
        )
        return block1_counts


# ============================================================================
# 7. 联邦训练流程（原 fed/federate.py）
# ============================================================================

def is_official_protocol(cfg):
    return cfg.data_protocol in SUPPORTED_PROTOCOLS


def record_dispatch(clients, res_clients, round_t):
    """Write this round's per-expert dispatch statistics, if logging is on."""
    logger = getattr(clients, "dispatch_logger", None)
    if logger is None:
        return None
    return logger.record(round_t, res_clients)


def _aggregate_train_metrics(client_metrics) -> dict:
    """Average per-client local training metrics, weighted by processed samples."""
    metrics = client_metrics or {}
    valid = [m for m in metrics.values() if int(m.get("num_samples", 0)) > 0]
    total_weight = sum(int(m["num_samples"]) for m in valid)
    if total_weight <= 0:
        return {
            "avg_train_loss": None,
            "avg_train_task_loss": None,
            "avg_train_aux_loss": 0.0,
            "avg_train_acc": None,
        }
    avg_loss = sum(float(m["train_loss"]) * int(m["num_samples"]) for m in valid) / total_weight
    avg_acc = sum(float(m["train_acc"]) * int(m["num_samples"]) for m in valid) / total_weight
    return {
        "avg_train_loss": float(avg_loss),
        "avg_train_task_loss": sum(m.get("train_task_loss", m["train_loss"]) * m["num_samples"]
                                   for m in valid) / total_weight,
        "avg_train_aux_loss": sum(m.get("train_aux_loss", 0.) * m["num_samples"]
                                  for m in valid) / total_weight,
        "avg_train_acc": float(avg_acc),
    }


def _average_aux_layers(metrics):
    totals = defaultdict(float)
    count = 0
    for client in metrics.values():
        count += client["num_samples"]
        for index, value in client.get("aux_by_layer", {}).items():
            totals[index] += value * client["num_samples"]
    return {index: value / count for index, value in totals.items() if count}


def _client_train_diagnostics(client_metrics) -> dict:
    """Per-client local training metrics in JSON-friendly form."""
    metrics = client_metrics or {}
    return {
        str(int(cid)): {
            "train_loss": float(item["train_loss"]),
            "train_acc": float(item["train_acc"]),
            "num_samples": int(item["num_samples"]),
        }
        for cid, item in metrics.items()
    }


def _round_dispatch_stats(res_clients) -> dict:
    """Compact per-round dispatch summary (pooled + per-client token counts)."""
    counts = res_clients.get("expert_token_counts") or {}
    if not counts:
        return {}
    per_client = {}
    for client_id, layer_counts in counts.items():
        if not layer_counts:
            continue
        per_client[int(client_id)] = {
            int(block): [int(v) for v in values] for block, values in layer_counts.items()
        }
    if not per_client:
        return {}
    blocks = sorted({block for layers in per_client.values() for block in layers})
    if not blocks:
        return {}
    num_experts = max(len(layers[b]) for layers in per_client.values() for b in layers)
    active_clients = [int(c) for c in res_clients.get("selected_clients", [])] or sorted(per_client)
    blocks_summary = {}
    for block in blocks:
        matrix = np.zeros((len(active_clients), num_experts), dtype=np.int64)
        for row_index, client_id in enumerate(active_clients):
            vector = per_client.get(client_id, {}).get(block)
            if vector is not None:
                width = min(len(vector), num_experts)
                matrix[row_index, :width] = vector[:width]
        pooled = [int(v) for v in matrix.sum(axis=0)]
        blocks_summary[str(block)] = {
            "tokens_per_expert": pooled,
            "total_tokens": int(sum(pooled)),
            "clients_using": [int(v) for v in (matrix > 0).sum(axis=0)],
        }
    clients_summary = {
        str(client_id): {
            str(block): list(per_client.get(client_id, {}).get(block, []))
            for block in blocks
        }
        for client_id in active_clients
    }
    return {"blocks": blocks_summary, "clients": clients_summary}


def FL_train(cfg, server, clients, dataset):
    """Run the complete federated learning training loop."""
    log = prepare(cfg, clients, server, dataset)
    train_start_time = time.time()
    log.info(f"\n-----Start training ({cfg.device})-----")
    round_results = []
    best_acc = 0.0
    best_round = 0
    last_round = 0
    for t in range(0, cfg.T + 1):

        # Select the clients participating in this round.
        selected_clients = np.asarray(server.select_clients(frac=cfg.frac), dtype=np.int64)
        if getattr(cfg, "log_clients", False):
            log.info(f"Clients[{t}]: " + ",".join(str(int(c)) for c in selected_clients))

        # Let selected clients train locally and collect their updates.
        res_clients = clients.local_update(server.model, selected_clients, t)

        # Record per-expert token dispatch before the uploads are consumed.
        record_dispatch(clients, res_clients, t)
        moe_stats = _round_dispatch_stats(res_clients) if dispatch_logging_enabled(cfg) else {}

        # Aggregate client updates into the global model.
        server.aggregate(res_clients)
        del res_clients["models"]

        # Score the global model on the official test split.
        run_time = (time.time() - train_start_time) / 60
        eval_result = evaluate_server_test(
            cfg, server, dataset, log, phase="post_aggregate", round_t=t, run_time=run_time
        )
        test_loss = eval_result["loss"]
        test_accuracy = eval_result["acc"]
        last_round = int(t)
        if np.isfinite(test_loss) and np.isfinite(test_accuracy):
            test_acc_percent = float(test_accuracy * 100.0)
            if test_acc_percent > best_acc:
                best_acc = test_acc_percent
                best_round = int(t)
            round_results.append(
                {
                    "round_id": int(t),
                    "lr": res_clients["lr"],
                    "selected_clients": [int(c) for c in res_clients.get("selected_clients", [])],
                    "train_metrics": _aggregate_train_metrics(
                        res_clients.get("client_train_metrics")
                    ),
                    "test_metrics": {
                        "test_loss": float(test_loss),
                        "test_acc": test_acc_percent,
                    },
                    "best_acc": float(best_acc),
                    "aggregation_info": {"method": str(getattr(cfg, "alg", ""))},
                    "client_diagnostics": _client_train_diagnostics(
                        res_clients.get("client_train_metrics")
                    ),
                    "avg_train_aux_loss_by_layer": _average_aux_layers(res_clients.get("client_train_metrics", {})),
                    "moe_stats": moe_stats,
                }
            )
        if not np.isfinite(test_loss):
            log.info(f"Early stop due to the loss explosion at round {t}.")
            break
    save_run_outputs(
        cfg,
        server,
        round_results=round_results,
        best_acc=best_acc,
        best_round=best_round,
        last_round=last_round,
    )
    log.info(f"-----End training-----")
    log.info(f"Outputs saved to: {cfg.dir_res}")


def prepare(cfg, clients, server, dataset):
    """Prepare for training: log, partition summary, server test loader, dispatch logger."""
    log = get_logger(cfg.dir_res)
    if getattr(cfg, "log_clients", False):
        n_params = sum(p.numel() for p in server.model.parameters())
        log.info(f"Model: {cfg.model} | parameters: {n_params:,}")
        train_split = dataset["split_dict"]["train"]
        n_train = int(sum(len(v) for v in train_split.values()))
        log.info(
            f"Protocol: {cfg.data_protocol} | partition={cfg.partition} "
            f"alpha={cfg.dir_alpha} balance={cfg.balance} | clients={cfg.m} | "
            f"train={n_train} server_test={len(dataset['server_test'])} | seed={cfg.seed}"
        )
    partition_diag = save_partition_artifacts(cfg, dataset, log)
    init_digest = log_init_model_digest(cfg, server, log)
    prepare_server_test_loader(cfg, server, dataset)
    init_eval = evaluate_server_test(cfg, server, dataset, log, phase="init", round_t=0, run_time=0.0)
    clients.log = log
    clients.dispatch_logger = DispatchLogger(cfg, log, dataset)
    if clients.dispatch_logger.enabled:
        log.info("[dispatch] per-expert token counts will be recorded in summary.json")
    diagnostics = {
        "protocol": str(cfg.data_protocol),
        "partition_sha256": partition_diag["sha256"],
        "train_samples_total": int(partition_diag["total"]),
        "server_test_samples": int(len(dataset["server_test"])),
        "init_model_digest": init_digest,
        "initial_test_metrics": {
            "test_loss": float(init_eval["loss"]),
            "test_acc": float(init_eval["acc"] * 100.0),
        },
    }
    if server.algorithm is not None and hasattr(server.algorithm, "summary_lines"):
        try:
            diagnostics["parameter_split"] = list(server.algorithm.summary_lines())
        except Exception:
            pass
    server.run_diagnostics = diagnostics
    return log


def save_partition_artifacts(cfg, dataset, log):
    """Write fl_moe-style partition_summary.json and log the partition digest."""
    digest, total = partition_digest(dataset, cfg.m)

    train_split = dataset["split_dict"]["train"]
    counts = np.array([len(train_split.get(i, [])) for i in range(cfg.m)], dtype=np.int64)
    num_classes = int(getattr(cfg, "num_classes", 10))
    labels = np.asarray(dataset["train"].labels)
    client_class_counts = {}
    for client_id in range(cfg.m):
        idx = np.asarray(train_split.get(client_id, []), dtype=np.int64)
        if idx.size:
            class_counts = np.bincount(labels[idx].astype(np.int64), minlength=num_classes)
        else:
            class_counts = np.zeros(num_classes, dtype=np.int64)
        client_class_counts[str(client_id)] = {
            str(class_id): int(class_counts[class_id]) for class_id in range(num_classes)
        }

    is_dirichlet = str(getattr(cfg, "partition", "")).lower() in {"dir", "dirichlet"}
    partition_summary = {
        "partition_method": "dirichlet" if is_dirichlet else "iid",
        "sample_balance": "balanced" if bool(getattr(cfg, "balance", False)) else "unbalanced",
        "dirichlet_alpha": float(getattr(cfg, "dir_alpha", 0.1)) if is_dirichlet else None,
        "num_classes": num_classes,
        "num_clients": int(cfg.m),
        "client_sample_counts": {str(i): int(counts[i]) for i in range(cfg.m)},
        "client_sample_count_min": int(counts.min()),
        "client_sample_count_max": int(counts.max()),
        "client_sample_count_spread": int(counts.max() - counts.min()),
        "client_class_counts": client_class_counts,
    }
    with open(os.path.join(cfg.dir_res, "partition_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(partition_summary, fh, ensure_ascii=False, indent=2)

    summary_lines = [
        f"protocol={cfg.data_protocol}",
        f"num_clients={cfg.m}",
        f"train_samples_total={total}",
        f"expected_train_total={len(dataset['train'])}",
        f"server_test_samples={len(dataset['server_test'])}",
        f"partition={cfg.partition}",
        f"dir_alpha={cfg.dir_alpha}",
        f"balance={cfg.balance}",
        f"seed={cfg.seed}",
        f"per_client_min={int(counts.min())}",
        f"per_client_median={float(np.median(counts)):.1f}",
        f"per_client_max={int(counts.max())}",
        f"per_client_mean={float(counts.mean()):.2f}",
        f"sha256={digest}",
    ]
    for line in summary_lines:
        log.info(f"  [partition] {line}")
    return {"sha256": digest, "total": total}


def log_init_model_digest(cfg, server, log):
    """Compute a digest of the round-0 global weights and record it in the log."""
    digest = hashlib.sha256()
    for name, tensor in sorted(server.state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    hex_digest = digest.hexdigest()
    log.info(f"  [init] model sha256={hex_digest}")
    return hex_digest


def prepare_server_test_loader(cfg, server, dataset):
    """Build the server test loader once and cache it on the server object."""
    batch_size = int(getattr(cfg, "server_eval_bs", 256))
    generator = torch.Generator()
    generator.manual_seed(int(getattr(cfg, "seed", 0)) + 1)
    loader = DataLoader(
        dataset["server_test"],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        generator=generator,
        collate_fn=_pad_text if cfg.dataset in TEXT_LENGTHS else None,
    )
    server.eval_loader = loader
    return loader


def evaluate_server_test(cfg, server, dataset, log, phase, round_t, run_time=None):
    """Evaluate the global model on the official test split."""
    loader = getattr(server, "eval_loader", None)
    if loader is None:
        loader = prepare_server_test_loader(cfg, server, dataset)

    device = next(server.model.parameters()).device
    was_training = server.model.training
    server.model.eval()

    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            data, label = move_batch_to_device(batch, device)
            preds = server.model(data)
            batch_loss = server.model.loss(preds, label)
            n = int(label.shape[0])
            loss_sum += float(batch_loss.item()) * n
            correct += int((preds.argmax(dim=1) == label.view_as(preds.argmax(dim=1))).sum())
            total += n

    server.model.train(was_training)

    test_accuracy = correct / total if total else float("nan")
    test_loss = loss_sum / total if total else float("nan")

    if phase == "init":
        log.info(
            f"Server test (init)     | Loss: {test_loss:>7.3f} | "
            f"Accu: {test_accuracy:>7.3f} | n={total}"
        )
    else:
        time_text = f" | Total time: {run_time:>6.1f} min" if run_time is not None else ""
        log.info(
            f"Round: {round_t:>4d} | Loss: {test_loss:>7.3f} | "
            f"Accu: {test_accuracy:>7.3f} | n={total}{time_text}"
        )
    return {
        "loss": test_loss,
        "acc": test_accuracy,
        "correct": correct,
        "total": total,
    }


def save_run_outputs(
    cfg,
    server,
    round_results,
    best_acc: float,
    best_round: int,
    last_round: int,
) -> None:
    """Write summary.json and results.csv in the run directory."""
    summary = {
        "best_acc": float(best_acc),
        "best_round": int(best_round),
        "round_results": round_results,
        "train_state": {"round_id": int(last_round), "extra": {}},
        "diagnostics": dict(getattr(server, "run_diagnostics", {})),
    }
    summary_path = os.path.join(cfg.dir_res, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, allow_nan=False)

    csv_path = os.path.join(cfg.dir_res, "results.csv")
    columns = [
        "round_id",
        "selected_clients",
        "avg_train_loss",
        "avg_train_task_loss",
        "avg_train_aux_loss",
        "avg_train_aux_loss_by_layer_json",
        "moe_stats_json",
        "avg_train_acc",
        "test_loss",
        "test_acc",
        "best_acc",
        "lr",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for item in round_results:
            train_metrics = item["train_metrics"]
            test_metrics = item["test_metrics"]
            writer.writerow(
                [
                    int(item["round_id"]),
                    json.dumps(item["selected_clients"]),
                    train_metrics["avg_train_loss"],
                    train_metrics["avg_train_task_loss"],
                    train_metrics["avg_train_aux_loss"],
                    json.dumps(item["avg_train_aux_loss_by_layer"]),
                    json.dumps(item["moe_stats"]),
                    train_metrics["avg_train_acc"],
                    test_metrics["test_loss"],
                    test_metrics["test_acc"],
                    item["best_acc"],
                    item["lr"],
                ]
            )


def move_batch_to_device(batch, device):
    """Move a DataLoader batch to the specified device."""
    inputs, labels = batch
    data = inputs.to(device)
    labels = labels.to(device)
    return data, labels


# ============================================================================
# 8. 聚合器接口与公共聚合原语
# ============================================================================


class Aggregator:
    """服务端聚合策略接口。

    专家算法继承 ExpertAggregator，实现 aggregate_expert(ctx)。全模型算法实现 aggregate，
    并在文件末尾通过 ``base.main(ALGORITHM_NAME, build_aggregator)`` 启动。
    """

    # 设为 True 时客户端即使关闭 dispatch 日志也会统计 token 派发数。
    requires_activation_counts = False

    def __init__(self, cfg, model):
        self.cfg = cfg

    def method_name(self) -> str:
        return str(getattr(self.cfg, "alg", type(self).__name__.lower()))

    def aggregate(self, server, res_clients: dict) -> None:
        raise NotImplementedError


def shared_step(cfg, legacy_single_step=False):
    """Legacy FedAvg used server_lr for all tensors."""
    if legacy_single_step and getattr(cfg, "shared_step_policy", "legacy") == "legacy":
        return float(cfg.server_lr)
    return float(getattr(cfg, "shared_server_lr", 1.0))


@torch.no_grad()
def sample_weighted_fedavg_state(
    current_state: Dict[str, torch.Tensor],
    client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
    selected_client_ids: Sequence[int],
    client_weights: Sequence[float],
    step: float,
    skip_names: Optional[set] = None,
    only_names: Optional[set] = None,
    expert_step: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """按样本量加权做 FedAvg 参数更新（供各算法复用）。

    与原实现一致：按 ``selected_client_ids`` 顺序累加
    ``(client - current) * (w_i / sum w)``，其中 ``w_i`` 为通用客户端样本权重
    （``cfg.sample_weights``），再乘服务端步长 ``step``。
    """
    selected = list(selected_client_ids)
    weights = [float(client_weights[client_id]) for client_id in selected]
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("FedAvg requires at least one training sample.")

    skip_names = skip_names or ()
    next_state: Dict[str, torch.Tensor] = {}
    for name, current in current_state.items():
        if not current.is_floating_point() or name in skip_names:
            next_state[name] = current
            continue
        if only_names is not None and name not in only_names:
            next_state[name] = current
            continue
        update = torch.zeros_like(current)
        for client_id, weight in zip(selected, weights, strict=True):
            update.add_(client_state_by_id[client_id][name] - current, alpha=weight / total_weight)
        scale = expert_step if expert_step is not None and EXPERT_PARAM_PATTERN.match(name) else step
        next_state[name] = current + scale * update
    return next_state


def parse_expert_group_key(group_key: str) -> tuple:
    """Return ``(block_index, expert_index)`` encoded in an expert group key."""
    match = EXPERT_GROUP_KEY_PATTERN.match(group_key)
    if match is None:
        raise ValueError(f"Not an expert group key: {group_key}")
    return int(match.group("layer")), int(match.group("expert"))


def expert_group_keys(model: torch.nn.Module) -> List[str]:
    """Return the expected expert group keys of ``model`` in state-dict order."""
    keys = []
    for name, tensor in model.state_dict().items():
        if EXPERT_PARAM_PATTERN.match(name) and name.endswith((".weight", ".bias")):
            key = name.rsplit(".", 1)[0]
            if key not in keys:
                keys.append(key)
    return keys


@dataclass(frozen=True)
class _StateTensorSpec:
    """Metadata for flattening and restoring one state tensor."""

    name: str
    shape: Tuple[int, ...]
    numel: int


class CRAFTBase(Aggregator):
    """CRAFT 投影求解器与参数分组等公共机制。

    提供：
      * 扁平化状态切片的构建（按层分组）；
      * 每个 group 的 CRAFT 投影求解 ``_solve_layer_group_update``；
      * 分组更新堆叠与客户端权重归一化；
      * 通用 group 划分（expert/shared）供各算法重用。
    """

    def __init__(self, cfg, model: torch.nn.Module):
        """Initialize CRAFT state reused across communication rounds."""
        self.cfg = cfg
        self.reference_state = copy.deepcopy(model.state_dict())
        self.state_specs: List[_StateTensorSpec] = []
        self.flat_update_size = 0
        self.layer_group_slices = self._build_layer_group_slices(model)

    # ------------------------------------------------------------------ solver
    def _solve_layer_group_update(
        self,
        layer_client_updates: torch.Tensor,
        selected_client_weights: torch.Tensor,
        previous_layer_update: Optional[torch.Tensor],
        normalize_weights: bool = True,
    ) -> torch.Tensor:
        """
        Solve the CRAFT projection problem for one layer group.

        Variable names map to the paper notation as follows:
            - layer_client_updates: holds g_i^{t,q}.
            - update_directions: holds row-normalized local updates U(g_i^{t,q}).
            - reference_direction: holds hat{g}_t^q.
            - projection_residual: holds rho_t - U_t^q hat{g}_t^q.
        """
        if layer_client_updates.ndim != 2:
            raise ValueError("Layer client updates must be a 2-dimensional tensor.")

        layer_width = layer_client_updates.shape[1]
        client_update_norms = torch.linalg.vector_norm(layer_client_updates, dim=1)
        usable_client_mask = client_update_norms > 0
        if not torch.any(usable_client_mask):
            return layer_client_updates.new_zeros(layer_width)

        usable_updates = layer_client_updates[usable_client_mask]
        usable_update_norms = client_update_norms[usable_client_mask]
        raw_usable_weights = selected_client_weights[usable_client_mask]
        if normalize_weights:
            usable_client_weights = self._normalize_client_weights(raw_usable_weights)
        else:
            if raw_usable_weights.ndim != 1:
                raise ValueError("Client weights must be a 1-dimensional tensor.")
            if raw_usable_weights.numel() == 0:
                raise ValueError("Client weights cannot be empty.")
            if torch.any(raw_usable_weights < 0):
                raise ValueError("Client weights must be non-negative.")
            usable_client_weights = raw_usable_weights

        update_directions = torch.nan_to_num(
            usable_updates / usable_update_norms.unsqueeze(1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        reference_direction = self._normalized_reference_direction(
            previous_layer_update=previous_layer_update,
            layer_width=layer_width,
            like=layer_client_updates,
        )

        if usable_updates.shape[0] == 1:
            # A single usable direction is returned unchanged.
            return usable_updates[0]

        projection_residual = usable_client_weights - update_directions @ reference_direction
        pinv = torch.linalg.pinv(update_directions)
        layer_update = reference_direction + pinv @ projection_residual

        if torch.linalg.vector_norm(layer_update) <= 0:
            return layer_client_updates.new_zeros(layer_width)
        return layer_update

    def _normalized_reference_direction(
        self,
        previous_layer_update: Optional[torch.Tensor],
        layer_width: int,
        like: torch.Tensor,
    ) -> torch.Tensor:
        """Return the previous layer update as a unit vector, or zero in round 0."""
        if previous_layer_update is None:
            return like.new_zeros(layer_width)

        previous_layer_update = previous_layer_update.to(device=like.device, dtype=like.dtype)
        if previous_layer_update.numel() != layer_width:
            raise ValueError(
                "Previous layer update has incompatible width: "
                f"{previous_layer_update.numel()} != {layer_width}"
            )

        previous_update_norm = torch.linalg.vector_norm(previous_layer_update)
        if previous_update_norm > 0:
            return previous_layer_update / previous_update_norm
        return like.new_zeros(layer_width)

    # ------------------------------------------------------------- client data
    @staticmethod
    def _resolve_selected_client_ids(num_clients: int, res_clients: dict) -> List[int]:
        """Return selected client IDs; use all clients only when the key is absent."""
        raw_client_ids = res_clients.get("selected_clients")
        if raw_client_ids is None:
            raw_client_ids = range(num_clients)

        selected_client_ids = [int(client_id) for client_id in raw_client_ids]
        if not selected_client_ids:
            raise ValueError("CRAFT aggregation requires at least one selected client.")
        return selected_client_ids

    def _make_selected_client_weights(
        self,
        all_client_weights: Sequence[float],
        selected_client_ids: Sequence[int],
        like: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Build weights for selected clients, normalized unless ``normalize=False``."""
        raw_weights = like.new_tensor(
            [float(all_client_weights[client_id]) for client_id in selected_client_ids]
        )
        if normalize:
            return self._normalize_client_weights(raw_weights)
        if torch.any(raw_weights < 0):
            raise ValueError("Client weights must be non-negative.")
        return raw_weights

    def _make_uniform_client_weights(
        self,
        selected_client_ids: Sequence[int],
        like: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Build uniform weights (1/K) over selected clients unless ``normalize=False``."""
        count = len(list(selected_client_ids))
        if count == 0:
            raise ValueError("selected_client_ids cannot be empty.")
        weights = like.new_ones(count)
        if normalize:
            return self._normalize_client_weights(weights)
        return weights

    def _make_global_uniform_client_weights(
        self,
        selected_client_ids: Sequence[int],
        total_clients: int,
        like: torch.Tensor,
    ) -> torch.Tensor:
        """Build unnormalized uniform targets: rho_i = 1 / total_clients for each selected client."""
        count = len(list(selected_client_ids))
        if count == 0:
            raise ValueError("selected_client_ids cannot be empty.")
        total = int(total_clients)
        if total <= 0:
            raise ValueError("total_clients must be positive.")
        return like.new_full((count,), 1.0 / float(total))

    @staticmethod
    def _normalize_client_weights(weights: torch.Tensor) -> torch.Tensor:
        """Normalize non-negative weights, using uniform weights if all are zero."""
        if weights.ndim != 1:
            raise ValueError("Client weights must be a 1-dimensional tensor.")
        if weights.numel() == 0:
            raise ValueError("Client weights cannot be empty.")
        if torch.any(weights < 0):
            raise ValueError("Client weights must be non-negative.")

        total_weight = weights.sum()
        if total_weight.item() <= 0:
            return torch.full_like(weights, 1.0 / weights.numel())
        return weights / total_weight

    # ----------------------------------------------------------- layer groups
    def _build_layer_group_slices(self, model: torch.nn.Module) -> List[slice]:
        """Build contiguous flattened slices for CRAFT layer groups."""
        self._refresh_state_specs()
        normalization_owner_by_module = self._map_norm_to_previous_conv(model)
        layer_group_slices = self._build_contiguous_layer_slices(normalization_owner_by_module)
        if not layer_group_slices:
            raise ValueError("CRAFT could not build any layer group slices.")
        return layer_group_slices

    def _refresh_state_specs(self) -> None:
        """Refresh state-tensor metadata in flattening order."""
        self.state_specs = []
        self.flat_update_size = 0
        for name, tensor in self.reference_state.items():
            spec = _StateTensorSpec(
                name=name,
                shape=tuple(tensor.shape),
                numel=tensor.numel(),
            )
            self.state_specs.append(spec)
            self.flat_update_size += spec.numel

        if not self.state_specs:
            raise ValueError("CRAFT requires at least one state tensor.")

    def _build_contiguous_layer_slices(
        self,
        normalization_owner_by_module: Dict[str, str],
    ) -> List[slice]:
        """Group adjacent flattened tensors by their CRAFT layer-group key."""
        layer_group_slices: List[slice] = []
        offset = 0
        current_group_start = 0
        current_group_key: Optional[str] = None

        for spec in self.state_specs:
            next_group_key = self._layer_group_key(spec.name, normalization_owner_by_module)
            if current_group_key is None:
                current_group_key = next_group_key
                current_group_start = offset
            elif next_group_key != current_group_key:
                layer_group_slices.append(slice(current_group_start, offset))
                current_group_key = next_group_key
                current_group_start = offset
            offset += spec.numel

        if current_group_key is not None:
            layer_group_slices.append(slice(current_group_start, offset))
        return layer_group_slices

    def _layer_group_key(
        self,
        state_name: str,
        normalization_owner_by_module: Dict[str, str],
    ) -> str:
        """Return the layer-group key for a flattened state tensor."""
        if state_name.endswith((".weight", ".bias")):
            module_key = state_name.rsplit(".", 1)[0]
            return normalization_owner_by_module.get(module_key, module_key)
        return state_name

    def _map_norm_to_previous_conv(self, model: torch.nn.Module) -> Dict[str, str]:
        """Map normalization modules to the preceding convolution in the same block."""
        norm_types = (torch.nn.GroupNorm, torch.nn.LayerNorm)
        normalization_owner_by_module: Dict[str, str] = {}

        def walk(module: torch.nn.Module, prefix: str = "") -> None:
            previous_conv_name: Optional[str] = None
            for child_name, child in module.named_children():
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, torch.nn.modules.conv._ConvNd):
                    previous_conv_name = full_name
                elif isinstance(child, norm_types) and previous_conv_name is not None:
                    normalization_owner_by_module[full_name] = previous_conv_name
                walk(child, full_name)

        walk(model)
        return normalization_owner_by_module

    def _build_groups(self) -> None:
        """Attach names/specs to every CRAFT group and classify expert groups."""
        offsets = []
        cursor = 0
        for spec in self.state_specs:
            offsets.append((spec.name, tuple(spec.shape), int(spec.numel), cursor))
            cursor += spec.numel
        if cursor != self.flat_update_size:
            raise ValueError("Flattened state size does not match the state specs.")

        self.groups: List[dict] = []
        for layer_slice in self.layer_group_slices:
            specs = [
                (name, shape, numel)
                for name, shape, numel, start in offsets
                if start >= layer_slice.start and start + numel <= layer_slice.stop
            ]
            if not specs:
                raise ValueError("CRAFT produced an empty layer group.")
            names = [spec[0] for spec in specs]
            key = names[0]
            if key.endswith((".weight", ".bias")):
                key = key.rsplit(".", 1)[0]
            is_expert = all(EXPERT_PARAM_PATTERN.match(name) for name in names)
            self.groups.append(
                {
                    "key": key,
                    "names": names,
                    "specs": specs,
                    "slice": layer_slice,
                    "numel": int(layer_slice.stop - layer_slice.start),
                    "is_expert": bool(is_expert),
                }
            )

        self.expert_group_ids = [i for i, g in enumerate(self.groups) if g["is_expert"]]
        self.shared_group_ids = [i for i, g in enumerate(self.groups) if not g["is_expert"]]

        self.expert_names = set()
        for group_id in self.expert_group_ids:
            self.expert_names.update(self.groups[group_id]["names"])

        # Layout of the compact expert-only update vector.
        self.expert_specs: List[tuple] = []
        self.expert_group_sub_slices: List[tuple] = []
        cursor = 0
        for group_id in self.expert_group_ids:
            self.expert_specs.extend(self.groups[group_id]["specs"])
            width = self.groups[group_id]["numel"]
            self.expert_group_sub_slices.append((group_id, slice(cursor, cursor + width)))
            cursor += width
        self.expert_flat_size = cursor

        total = sum(g["numel"] for g in self.groups)
        expert_total = sum(self.groups[i]["numel"] for i in self.expert_group_ids)
        if total != self.flat_update_size:
            raise ValueError("CRAFT groups do not cover the full flattened state.")
        if expert_total != self.expert_flat_size:
            raise ValueError("Expert group widths are inconsistent.")
        self.total_numel = total
        self.expert_numel = expert_total
        self.shared_numel = total - expert_total

    def _stack_group_updates(
        self,
        group: dict,
        client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
        current_state: Dict[str, torch.Tensor],
        selected_client_ids: Sequence[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Build one row per client holding the deltas of a single CRAFT group."""
        rows = []
        for client_id in selected_client_ids:
            client_state = client_state_by_id[client_id]
            chunks = []
            for name, _shape, _numel in group["specs"]:
                global_tensor = current_state[name].to(device)
                client_tensor = client_state[name].to(device)
                chunks.append((global_tensor - client_tensor).reshape(-1))
            rows.append(torch.cat(chunks))
        return torch.stack(rows, dim=0)


@dataclass(frozen=True)
class ExpertContext:
    """One FC group. Rows are global minus local, ordered like client_ids.

    weights follows expert_rho_mode (sample shares by default). The previous
    update is the unscaled solver output. Treat all input tensors as read-only.
    """
    round_id: int
    group_key: str
    block_id: int
    expert_id: int
    fc_name: str
    client_ids: Tuple[int, ...]
    previous_client_ids: Tuple[int, ...]
    client_updates: torch.Tensor
    weights: torch.Tensor
    normalize_weights: bool
    previous_update: Optional[torch.Tensor]
    token_counts: Optional[dict]
    route_mass: Optional[dict] = None


class ExpertAggregator(CRAFTBase):
    """Shared FedAvg, group construction, history and model writeback."""

    legacy_single_step = False

    def weight_mode(self, cfg):
        return resolve_expert_rho_mode(cfg)

    def aggregate_expert(self, ctx: ExpertContext) -> torch.Tensor:
        """Return one flat, unscaled update. The framework subtracts it."""
        raise NotImplementedError

    def __init__(self, cfg, model: torch.nn.Module):
        """Build the CRAFT layer groups and split them into expert/shared sets."""
        super().__init__(cfg, model)
        self.expert_step_size = float(getattr(cfg, "server_lr", 0.1))
        self.shared_step_size = shared_step(cfg, self.legacy_single_step)
        # The history is kept per expert group instead of as one flat vector.
        self.round_id = 0
        self.previous_client_ids: Tuple[int, ...] = ()
        self.previous_expert_updates: Dict[str, torch.Tensor] = {}
        # rho source for the expert groups: "sample_count" (train images) or
        # "activation_count" (tokens dispatched to that layer/expert this round).
        self.expert_rho_mode = self.weight_mode(cfg)
        # Counters for the activation rho variant logs.
        self._activation_rounds = 0
        self._activation_zero_weight_groups = 0
        self._build_groups()
        if not self.expert_group_ids:
            raise ValueError("No expert parameter groups were found for expert aggregation.")
        self._log_group_summary()

    # -------------------------------------------------------------- aggregate
    @torch.no_grad()
    def aggregate(self, server, res_clients: dict) -> None:
        """Aggregate shared tensors once and delegate each expert group."""
        selected_client_ids = self._resolve_selected_client_ids(server.cfg.m, res_clients)
        current_state = server.state
        client_state_by_id = res_clients["models"]
        device = next(server.model.parameters()).device

        missing = [cid for cid in selected_client_ids if cid not in client_state_by_id]
        if missing:
            raise KeyError(f"Missing local model states for clients: {missing}")

        # The CRAFT alignment target can be the per-client sample count, this
        # round's token dispatch counts, or a uniform target; *_unnorm variants
        # keep raw values and skip solver-side normalization.
        normalize_rho = self.expert_rho_mode not in UNNORMALIZED_RHO_MODES
        rho_token_counts = None
        if self.expert_rho_mode in TOKEN_COUNT_RHO_MODES:
            rho_token_counts = res_clients.get("expert_token_counts")
            if rho_token_counts is None:
                raise KeyError(
                    "activation-count weighted expert updates require "
                    "res_clients['expert_token_counts'] from the client pass."
                )
            absent = [cid for cid in selected_client_ids if cid not in rho_token_counts]
            if absent:
                raise KeyError(f"Missing expert token counts for clients: {absent}")
            self._activation_rounds += 1

        rho_layer_token_totals = None
        if self.expert_rho_mode == "activation_count_unnorm":
            rho_layer_token_totals = self._layer_token_totals(
                rho_token_counts, selected_client_ids
            )

        # Shared parameters: sample-count weighted FedAvg with step 1.0.
        next_state = self._shared_fedavg_state(
            current_state=current_state,
            client_state_by_id=client_state_by_id,
            selected_client_ids=selected_client_ids,
        )

        client_ids = tuple(selected_client_ids)
        # Each group is stacked on its own so peak GPU memory stays at one
        # group (100 x 263,168) instead of the full expert vector.
        next_history: Dict[str, torch.Tensor] = {}
        for group_id in self.expert_group_ids:
            group = self.groups[group_id]
            group_client_updates = self._stack_group_updates(
                group=group,
                client_state_by_id=client_state_by_id,
                current_state=current_state,
                selected_client_ids=selected_client_ids,
                device=device,
            )
            if self.expert_rho_mode == "uniform":
                selected_client_weights = self._make_uniform_client_weights(
                    selected_client_ids,
                    like=group_client_updates,
                )
            elif self.expert_rho_mode == "uniform_unnorm":
                selected_client_weights = self._make_global_uniform_client_weights(
                    selected_client_ids,
                    server.cfg.m,
                    like=group_client_updates,
                )
            elif self.expert_rho_mode == "sample_count_unnorm":
                selected_client_weights = self._make_selected_client_weights(
                    all_client_weights=server.cfg.sample_weights,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=False,
                )
            elif self.expert_rho_mode in (
                "sample_activation_count",
                "sample_activation_count_normalized",
            ):
                sample_share = self._make_selected_client_weights(
                    all_client_weights=server.cfg.sample_weights,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=True,
                )
                activation_share = self._activation_client_weights(
                    group_key=group["key"],
                    token_counts=rho_token_counts,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=True,
                )
                product_weights = sample_share * activation_share
                if self.expert_rho_mode == "sample_activation_count_normalized":
                    selected_client_weights = self._normalize_client_weights(
                        product_weights
                    )
                else:
                    selected_client_weights = product_weights
            elif self.expert_rho_mode in TOKEN_COUNT_RHO_MODES:
                layer_token_total = None
                if rho_layer_token_totals is not None:
                    block_index, _ = parse_expert_group_key(group["key"])
                    layer_token_total = rho_layer_token_totals.get(block_index, 0.0)
                selected_client_weights = self._activation_client_weights(
                    group_key=group["key"],
                    token_counts=rho_token_counts,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                    normalize=normalize_rho,
                    layer_token_total=layer_token_total,
                )
            else:
                selected_client_weights = self._make_selected_client_weights(
                    all_client_weights=server.cfg.sample_weights,
                    selected_client_ids=selected_client_ids,
                    like=group_client_updates,
                )
            key = group["key"]
            block, expert = parse_expert_group_key(key)
            layer_update = self.aggregate_expert(ExpertContext(
                round_id=self.round_id, group_key=key, block_id=block,
                expert_id=expert, fc_name=key.rsplit(".", 1)[1],
                client_ids=client_ids, previous_client_ids=self.previous_client_ids,
                client_updates=group_client_updates, weights=selected_client_weights,
                normalize_weights=normalize_rho,
                previous_update=self.previous_expert_updates.get(key),
                token_counts=res_clients.get("expert_token_counts"),
                route_mass=res_clients.get("expert_route_mass"),
            ))
            if layer_update.shape != (group_client_updates.size(1),):
                raise ValueError(f"Invalid update shape for {key}: {layer_update.shape}")
            del group_client_updates
            next_history[group["key"]] = layer_update.detach().clone()

            cursor = 0
            for name, shape, numel in group["specs"]:
                block = layer_update[cursor : cursor + numel].view(shape)
                cursor += numel
                target = current_state[name]
                scaled = (self.expert_step_size * block).to(target.device)
                next_state[name] = target - scaled


        if rho_token_counts is not None:
            self._log_activation_summary(rho_token_counts, selected_client_ids)

        apply_model_state(server.model, next_state)
        server.state = server.model.state_dict()
        self.previous_expert_updates = next_history
        self.previous_client_ids = client_ids
        self.round_id += 1

    def _layer_token_totals(
        self,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
    ) -> Dict[int, float]:
        """Total dispatched tokens per MoE layer across all experts of selected clients."""
        totals: Dict[int, float] = {}
        for client_id in selected_client_ids:
            for block_index, values in token_counts[client_id].items():
                key = int(block_index)
                totals[key] = totals.get(key, 0.0) + float(sum(values))
        return totals

    def _activation_client_weights(
        self,
        group_key: str,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
        like: torch.Tensor,
        normalize: bool = True,
        layer_token_total: Optional[float] = None,
    ) -> torch.Tensor:
        """Per-group rho built from this round's token dispatch counts.

        The counts are raw dispatch totals, so both the client's image count and
        its routing preference for this expert are reflected. The solver applies
        its usual non-zero-update filter and re-normalises over that subset, so
        the result matches ``train_images / sum over V`` for the sample variant.
        """
        block_index, expert_index = parse_expert_group_key(group_key)
        raw_weights = []
        for client_id in selected_client_ids:
            layer_counts = token_counts[client_id].get(block_index)
            if layer_counts is None:
                raise KeyError(
                    f"Client {client_id} reported no expert counts for block {block_index}."
                )
            if expert_index >= len(layer_counts):
                raise ValueError(
                    f"Client {client_id} reported {len(layer_counts)} experts for block "
                    f"{block_index}, cannot index expert {expert_index}."
                )
            raw_weights.append(float(layer_counts[expert_index]))
        weights = like.new_tensor(raw_weights)
        if float(weights.sum()) <= 0:
            # The normalized solver falls back to uniform weights; count it so
            # the run log shows how often the activation target degenerates.
            self._activation_zero_weight_groups += 1
        if normalize:
            return self._normalize_client_weights(weights)
        if layer_token_total is None:
            raise ValueError("activation_count_unnorm requires layer_token_total.")
        total = float(layer_token_total)
        if total <= 0.0:
            return torch.zeros_like(weights)
        return weights / total

    def _log_activation_summary(
        self,
        token_counts: Dict[int, Dict[int, List[int]]],
        selected_client_ids: Sequence[int],
    ) -> None:
        """Log dispatch totals and activation-vs-sample rho gaps every save_freq rounds."""
        every = int(getattr(self.cfg, "save_freq", 25) or 25)
        if every <= 0:
            return
        # Always log the first round so the routing distribution is visible early.
        if self._activation_rounds != 1 and self._activation_rounds % every != 0:
            return

        sample_raw = [float(self.cfg.sample_weights[client_id]) for client_id in selected_client_ids]
        sample_total = sum(sample_raw)
        sample_rho = (
            [w / sample_total for w in sample_raw]
            if sample_total > 0
            else [1.0 / len(sample_raw)] * len(sample_raw)
        )

        lines = [
            f"==== activation rho | round {self._activation_rounds} ====",
            f"selected clients: {len(selected_client_ids)} | "
            f"zero-weight expert groups so far: {self._activation_zero_weight_groups}",
        ]
        block_indices = sorted(
            {block for client_id in selected_client_ids for block in token_counts[client_id]}
        )
        for block_index in block_indices:
            columns = [
                token_counts[client_id].get(block_index, []) for client_id in selected_client_ids
            ]
            num_experts = max((len(column) for column in columns), default=0)
            totals = [
                sum(column[expert] for column in columns if len(column) > expert)
                for expert in range(num_experts)
            ]
            zero_dispatch = sum(1 for column in columns if not column or sum(column) == 0)
            gaps = []
            for expert in range(num_experts):
                raw = [
                    float(column[expert]) if len(column) > expert else 0.0
                    for column in columns
                ]
                total = sum(raw)
                act_rho = [w / total for w in raw] if total > 0 else sample_rho
                gaps.append(max(abs(a - b) for a, b in zip(act_rho, sample_rho, strict=True)))
            if not gaps:
                lines.append(f"  block {block_index}: no dispatch recorded")
                continue
            lines.append(
                f"  block {block_index}: tokens per expert {totals} | "
                f"zero-dispatch clients {zero_dispatch}/{len(selected_client_ids)} | "
                f"max |activation rho - sample rho| {max(gaps):.4f}"
            )

        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            try:
                log = get_logger(dir_res)
                for line in lines:
                    log.info(line)
                return
            except OSError:
                pass
        for line in lines:
            print(line, flush=True)

    @torch.no_grad()
    def _shared_fedavg_state(
        self,
        current_state: Dict[str, torch.Tensor],
        client_state_by_id: Dict[int, Dict[str, torch.Tensor]],
        selected_client_ids: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """Sample-weighted FedAvg update for every non-expert tensor."""
        return sample_weighted_fedavg_state(
            current_state=current_state,
            client_state_by_id=client_state_by_id,
            selected_client_ids=selected_client_ids,
            client_weights=self.cfg.sample_weights,
            step=self.shared_step_size,
            skip_names=self.expert_names,
        )

    # ------------------------------------------------------------------- logs
    def summary_lines(self) -> List[str]:
        """Return a human-readable description of the parameter split."""
        lines = [f"==== {self.method_name()} parameter split ===="]
        lines.append(
            f"total parameters: {self.total_numel:,} | CRAFT layer groups: {len(self.groups)}"
        )
        lines.append(
            f"expert groups: {len(self.expert_group_ids)} ({self.expert_numel:,} params, "
            f"server step {self.expert_step_size:g}) | shared groups: "
            f"{len(self.shared_group_ids)} ({self.total_numel - self.expert_numel:,} params, "
            f"FedAvg server step {self.shared_step_size:g})"
        )
        lines.append(f"input weight mode: {self.expert_rho_mode}")
        for group in self.groups:
            tag = "Expert" if group["is_expert"] else "FedAvg"
            lines.append(f"  [{tag:>6s}] {group['key']:<44s} {group['numel']:>10,d}")
        router_keys = [g["key"] for g in self.groups if g["key"].endswith(".ffn.router")]
        if router_keys:
            lines.append(
                "router groups (must be FedAvg): "
                + ", ".join(router_keys)
                + " | all shared: "
                + str(all(not g["is_expert"] for g in self.groups if g["key"] in router_keys))
            )
        return lines

    def _log_group_summary(self) -> None:
        """Write the parameter split into the run log (best effort)."""
        lines = self.summary_lines()
        dir_res = getattr(self.cfg, "dir_res", None)
        if dir_res:
            try:
                log = get_logger(dir_res)
                for line in lines:
                    log.info(line)
                return
            except OSError:
                pass
        for line in lines:
            print(line, flush=True)


# ============================================================================
# 9. 服务端与入口（原 fed/server.py + main_train.py）
# ============================================================================


class Server:
    """Server-side operations for federated learning."""

    def __init__(self, cfg, algorithm_builder):
        """Initialize the server with the global model and aggregation policy."""
        self.cfg = cfg
        self.model = init_model(cfg)
        self.state = self.model.state_dict()
        self.algorithm = algorithm_builder(cfg, self.model) if algorithm_builder else None
        if self.algorithm is not None and getattr(
            self.algorithm, "requires_activation_counts", False
        ):
            cfg.algorithm_needs_activation_counts = True
        if hasattr(self.algorithm, "shared_step_size"):
            cfg.effective_shared_server_lr = self.algorithm.shared_step_size
            cfg.effective_expert_server_lr = self.algorithm.expert_step_size
        save_config(cfg)
        self.active_clients = None

    def select_clients(self, frac):
        """Randomly select clients to participate in the current round."""
        # frac <= 1 is a participation ratio; frac > 1 is treated as an absolute count.
        num = int(np.ceil(frac if frac > 1 else frac * self.cfg.m))
        # Always select at least one client and at most all clients.
        num = max(1, min(num, self.cfg.m))
        self.active_clients = np.random.choice(range(self.cfg.m), num, replace=False)
        return self.active_clients

    def aggregate(self, res_clients: dict):
        """Delegate model aggregation to the attached algorithm."""
        if self.algorithm is None:
            raise RuntimeError("No aggregation algorithm was provided to Server.")
        self.algorithm.aggregate(self, res_clients)


def run_experiment(cfg, aggregator_builder: Callable):
    """Set up data, server, clients, and run the federated training loop."""
    set_seed(cfg.seed)
    select_device(cfg)
    dataset = init_dataset(cfg)
    server = Server(cfg, aggregator_builder)
    clients = Clients(cfg, dataset)
    clients.local_policy = getattr(server.algorithm, "local_policy", None)
    FL_train(cfg, server, clients, dataset)


def main(algorithm_name: str, aggregator_builder: Callable):
    """Common executable entry for every algorithm file under algorithms/."""
    arg = args_parser(algorithm_name)
    cfg = load_cfg(arg, algorithm_name=algorithm_name)
    run_experiment(cfg, aggregator_builder)
    return 0
