<h1 align="center">CRAFT: Conflict-Resolved Aggregation for <br/> Federated Training</h1>

<h4 align="center"><a href="https://iziqi.github.io/">Ziqi Wang</a>, <a href="https://qiauil.github.io/">Qiang Liu</a>, and <a href="https://ge.in.tum.de/about-n-thuerey/">Nils Thuerey</a></h4>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/loc/paris/poster/152651"><img src="https://img.shields.io/badge/NeurIPS-2026-5B3F91" alt="CRAFT at NeurIPS 2026"/></a>
  <a href="https://iziqi.github.io/assets/images/publications/poster_CRAFT.pdf"><img src="https://img.shields.io/badge/Poster-PDF-6C757D" alt="CRAFT poster PDF"/></a>
  <a href="https://arxiv.org/abs/2605.21317"><img src="https://img.shields.io/badge/arXiv-2605.21317-b31b1b?logo=arxiv" alt="Read on arXiv"/></a>
</p>

<p align="center">
  <img src="dataset/asset/fig_curves.png" alt="CRAFT accuracy curves" width="920"/>
</p>

## Overview

This repository implements **CRAFT**, a federated learning framework designed for robust global aggregation under heterogeneous client data distributions. The current training pipeline supports CRAFT as the server-side aggregation algorithm and integrates configurable client sampling, local training, data partitioning, evaluation, and result logging. For more details, please refer to our **[paper](https://arxiv.org/abs/2605.21317)**.

## Repository structure

```text
.
├── algorithms/
│   ├── base.py                # 公共框架：配置、数据、模型、客户端、训练循环、CRAFT 求解器、日志
│   ├── fedavg.py              # 样本量加权 FedAvg 基线
│   ├── craft.py               # CRAFT（全模型）
│   ├── expert_craft.py        # 专家 FFN 走 CRAFT，其余 FedAvg
│   └── expert_act_fedavg.py   # 专家按激活次数加权的 FedAvg
├── cfgs/                      # 实验 YAML 配置
├── dataset/                   # 数据集文件
└── 200抽20结果/               # 既有实验结果
```

## Usage

在仓库根目录直接运行对应算法文件，算法名由入口脚本决定（配置里的 `alg` 会被覆盖）：

```bash
python algorithms/craft.py --cfg cfgs/cifar10_switch_vit_official.yaml
python algorithms/expert_craft.py --cfg cfgs/cifar10_switch_vit_official.yaml --m 200 --frac 20
```

默认输出目录为 `outputs/<run_name>/`，`run_name` 默认取算法名，重名时自动使用 `_v2`、`_v3` 后缀；也可以用 `--run_name`（或旧参数 `--tag`）和 `--output_dir` 指定。一次运行生成 5 个文件：

```text
outputs/<run_name>/
├── config_used.yaml          # 本次运行的完整配置快照
├── partition_summary.json    # 数据划分摘要（各客户端样本数、类别分布等）
├── train.log                 # 训练日志
├── results.csv               # 每轮指标表（列与 fl_moe 对齐）
└── summary.json              # 完整训练摘要 + 诊断信息（init digest、dispatch 等）
```

## 新增专家聚合算法

只需在 `algorithms/` 下新增一个文件，无需修改 `base.py`：

1. `import base`；
2. 继承 `base.Aggregator`（普通聚合）或 `base.CRAFTBase`（复用 CRAFT 分组与投影求解器），实现 `aggregate(self, server, res_clients)`；
3. 提供 `build_aggregator(cfg, model)`，并在文件末尾调用 `base.main(ALGORITHM_NAME, build_aggregator)`。

若算法在关闭 dispatch 日志时仍需要客户端 token 计数，在聚合器类上设置 `requires_activation_counts = True`。

## Citation

If this code is useful for your research, please cite the paper:

```bibtex
@inproceedings{wang2026CRAFT,
  title     = {{CRAFT}: Conflict-Resolved Aggregation for Federated Training},
  author    = {Ziqi Wang and Qiang Liu and Nils Thuerey},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgments

Funded by the European Union's Horizon Europe MSCA project [ModConFlex](https://modconflex.uni-wuppertal.de/en/) (grant number 101073558)

<img src="dataset/asset/logo_ModConFlex.jpg" alt="ModConFlex" height="63"/> <img src="dataset/asset/logo_EU.png" alt="Funded by the EU" height="64"/>
