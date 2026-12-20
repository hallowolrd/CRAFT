# CRAFT · Manifold

本分支研究联邦 Switch ViT 的专家聚合。R5-C 是主方法，R5-B 用于消融时间衰减。两者对每个专家的 FC1、FC2 分别求解，Router 和其他共享参数均使用按样本量加权的 FedAvg。

## 快速运行

在仓库根目录执行。先安装与设备匹配的 PyTorch 和 torchvision，再安装其余依赖。训练默认使用 CUDA，CPU 测试无需下载 CIFAR-10。

```bash
python -m pip install numpy Pillow pytz omegaconf pytest
python -m pytest -q tests
python run_manifold.py --dry-run
python run_manifold.py R5-C
```

单独运行消融用 `python run_manifold.py R5-B`。运行两组用 `python run_manifold.py --all`，按 R5-B、R5-C 顺序执行。可以传入 `--seed`、`--T` 和 `--output-dir`。

统一配置为 `cfgs/cifar10_switch_vit_unified.yaml`。启动脚本将 YAML 中的 1000 客户端、每轮 100 人覆盖为 **200 客户端、每轮 20 人**。默认 T=500、seed=77、CIFAR-10、Dirichlet α=0.1、Top-2、专家步长 0.1、共享步长 1.0。

## 对照实验

使用相同参数运行 ExpertCRAFT。直接调用算法文件时请显式指定客户端数量和采样数。

```bash
python -u algorithms/expert_craft.py --cfg cfgs/cifar10_switch_vit_unified.yaml \
  --m 200 --frac 20 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 \
  --expert_rho_mode sample_count --run_name B0 --output_dir outputs/manifold_s77_T500
```

| algorithms 下的入口 | 聚合方式 |
| --- | --- |
| expert_craft.py | 每个专家的两个线性层分别执行 CRAFT |
| expert_joint_craft.py | 同一专家的两个线性层合并执行 CRAFT |
| craft.py | 全模型 CRAFT |
| fedavg.py | 样本量加权 FedAvg |
| expert_fedavg.py | 通过专家接口执行 FedAvg |

若要执行全步长 FedAvg，两个 FedAvg 入口均传入 `--server_lr 1.0 --shared_server_lr 1.0`。

## 方法和结果核验

`expert_manifold.py` 缓存缺席客户端最近一次有效的专家方向，使用最近 10 轮的历史。R5-B 按样本量加权，R5-C 再乘以 0.9 的历史轮龄次方，随后归一化。直接调用时指定 `--manifold_mode R5-C` 或 `--manifold_mode R5-B`。可调参数为 `--history_window`、`--memory_decay`（仅 R5-C）和 `--max_angle`（默认 0.1 弧度）。

`manifold_ops.py` 在当前客户端更新的零空间内旋转历史分量。只有负冲突损失下降且投影和范数误差均不超过 1e-5 时才接受旋转，否则回退到 CRAFT。

默认结果写入 `outputs/manifold_s77_T500/` 下各自的运行目录。对比 `results.csv` 前，先用 `config_used.yaml`、`summary.json` 和每轮客户端记录核对参数、初始化指纹、数据划分和采样顺序。

`manifold.csv` 每轮每个专家参数组一行。检查 `status`、`rotation_angle`、`conflict_before`、`conflict_after`、`projection_drift` 和 `norm_error`。冲突指标衡量历史方向的一致性，实际准确率以测试结果为准。
