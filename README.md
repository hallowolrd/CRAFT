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
│   └── expert_craft.py        # 专家 FFN 走 CRAFT，其余 FedAvg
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

## 共享步长与复现

新实验使用 `cfgs/cifar10_switch_vit_unified.yaml`（`shared_step_policy: unified`）。以下两个入口使用相同的客户端设置，专家步长为 0.1，共享参数按样本量做 FedAvg，步长为 1.0。

```bash
python algorithms/expert_craft.py --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20
python algorithms/fedavg.py --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20
```

| 入口 | 原配置（共享 / 专家） | 统一配置（共享 / 专家） |
| --- | --- | --- |
| fedavg | 0.1 / 0.1 | 1.0 / 0.1 |
| expert_craft、expert_conflict、expert_reliable | 1.0 / 0.1 | 1.0 / 0.1 |

FedAvg 的步长表示从本轮全局参数向客户端加权平均值移动的比例。0.1 表示走完差值的 10%，1.0 表示直接采用加权平均值。标准全参数 FedAvg 可用以下命令运行。

```bash
python algorithms/fedavg.py --cfg cfgs/cifar10_switch_vit_unified.yaml --server_lr 1.0 --m 200 --frac 20
```

旧命令继续使用 `cfgs/cifar10_switch_vit_official.yaml`。未配置策略时默认为 legacy。显式传入 `--shared_server_lr 1.0` 也可切换到统一模式。两种模式的专家步长均由 `--server_lr` 控制。做对比时核对 config_used.yaml 的 effective_shared_server_lr 和 effective_expert_server_lr。全模型 craft.py 对全部参数做投影，不适用共享 FedAvg，请使用原配置。

## 新增专家聚合算法

在 algorithms 下新增一个文件即可。以下示例复用原版投影，可直接替换方法体。

```python
import base

class MyExpert(base.ExpertAggregator):
    def aggregate_expert(self, ctx):
        return self._solve_layer_group_update(
            ctx.client_updates, ctx.weights, ctx.previous_update, ctx.normalize_weights
        )

if __name__ == "__main__":
    base.main("my_expert", MyExpert)
```

框架逐组调用 aggregate_expert，输入每行是全局参数减去对应客户端参数。返回一维、未乘步长的更新，框架负责减去该更新乘以专家步长、保存历史并写回模型。ctx.weights 按 expert_rho_mode 构造。ctx.previous_update 为该组上轮的未缩放更新，首轮为 None。ctx 还提供 round_id、group_key、block_id、expert_id、fc_name、client_ids、previous_client_ids 和 token_counts。需要路由计数时设置类属性 requires_activation_counts = True。无需在 base.py 注册新算法。

在仓库根目录运行 `python algorithms/test_expert_framework.py` 检查两种步长策略、路由计数开关及跨轮历史。另有 `python algorithms/test_conflict.py` 和 `python algorithms/test_reliable.py`。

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
