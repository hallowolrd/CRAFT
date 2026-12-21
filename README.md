# HERA · 联邦混合专家模型的专家聚合

主方法为 A6（R5-C）。四种算法共用 `algorithms/base.py` 中的客户端训练、采样、模型和评估逻辑。路由器及其他共享参数按样本量加权执行 FedAvg，下面的命令统一使用共享步长 1.0 和专家步长 0.1。

## 准备环境

在仓库根目录使用 Python 3.10 或更高版本。先安装与设备匹配的 PyTorch 和 torchvision，再安装依赖并运行 CPU 回归测试。测试无需下载 CIFAR-10。

```bash
python -m pip install numpy Pillow pytz omegaconf pytest
python -m pytest -q tests
```

## 复现 A6

统一配置保留原有的 1000 客户端、每轮 100 人。复现 A6 时请保留命令中的 `--m 200 --frac 20`。默认使用 CUDA，数据集为 CIFAR-10，Dirichlet α 为 0.1。Switch ViT 使用 Top-2 路由，无容量限制和负载均衡损失。

```bash
python -u algorithms/expert_manifold.py --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20 --seed 77 --T 500 --run_name A6
```

A6 默认使用 `--manifold_mode R5-C --history_window 10 --memory_decay 0.9 --max_angle 0.35`，兼容原 A6 的显式参数。每个专家的 FC1 和 FC2 分开聚合，共 24 组。每组缓存客户端最近一次非零方向，排除本轮参与者，删除超过 10 轮的记录。历史权重为样本量乘以 0.9 的轮龄次方，再归一化。

算法在当前更新的零空间中旋转历史分量，初始角度为 0.35 弧度，最多减半 5 次。只有负冲突损失严格降低，且投影漂移和相对范数误差均不超过 1e-5 时才接受旋转，否则保留 CRAFT 解。

## 对比实验

以下命令依次运行分层 CRAFT、按样本量加权的专家 FedAvg 和专家内联合 CRAFT。联合方法将同一专家的 FC1 和 FC2 合并求解。若单独需要全步长 FedAvg，可在第二条命令追加 `--server_lr 1.0`。

```bash
python -u algorithms/expert_craft.py --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20 --seed 77 --T 500 --run_name B0
python -u algorithms/expert_fedavg.py --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20 --seed 77 --T 500 --run_name ExpertFedAvg
python -u algorithms/expert_joint_craft.py --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20 --seed 77 --T 500 --run_name ExpertJointCRAFT
```

## 实验记录

每次运行写入 `outputs/<run_name>/`，重名时自动追加版本号。用 `config_used.yaml` 和 `partition_summary.json` 核对配置和划分，用 `results.csv` 和 `summary.json` 查看指标。A6 额外记录 `manifold.csv`，包含每组的历史缓存、冲突、旋转角度和约束误差。

旧批量入口已移除。如需复查历史消融，请使用此前的 [fb8eed6 版本](https://github.com/hallowolrd/CRAFT/tree/fb8eed6ad3c7dacd0ae21f786b1cddeae3be2121)。
