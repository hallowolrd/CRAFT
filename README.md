# HERA 项目启动指南

在 `manifold` 分支运行 CIFAR-10 联邦学习实验。主方法是 HERA（A6 / R5-C）。所有训练命令均在仓库根目录执行，无需额外的 YAML 配置文件。

Switch ViT 默认隐藏维度为 128，FFN 隐藏维度为 512。复现原有实验时，将下方命令中的 `--dim 128` 换成 `--dim 256`，并用不同的 `--run_name` 区分结果，例如 `A6_d256`。同一组算法对比请保持维度一致，运行后可在 `config_used.yaml` 中核对 `dim`。

## 1. 准备环境

首次获取项目时执行以下命令。已有本地仓库时，直接进入项目根目录并切换到 `manifold` 分支。

```bash
git clone --branch manifold --single-branch https://github.com/hallowolrd/CRAFT.git
cd CRAFT
```

使用 Python 3.10 或更高版本。先安装与本机 CUDA 环境匹配的 PyTorch 和 torchvision，再安装其余依赖并检查 GPU 是否可用。

```bash
python -m pip install numpy Pillow pytz omegaconf pytest
python -c "import torch, torchvision; print('CUDA available:', torch.cuda.is_available())"
```

训练默认使用 CUDA。首次运行会自动下载 CIFAR-10 到 `dataset/`，已有完整数据时会复用本地缓存。可先运行 CPU 测试检查环境和启动参数，无需下载数据。

```bash
python -m pytest -q tests
```

## 2. 启动主方法 HERA（A6）

复制下面一条命令即可按常用配置训练。首次运行的结果保存在 `outputs/A6/`。

```bash
python -u algorithms/expert_manifold.py --dim 128 --m 200 --frac 20 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --history_window 10 --memory_decay 0.9 --max_angle 0.35 --run_name A6
```

## 3. 启动对比实验

每条命令独立启动一次训练。请保留 `--shared_server_lr 1.0`，该参数会启用统一的共享步长，确保四种算法对路由器和其他共享参数采用相同的按样本量加权的 FedAvg 更新。

### ExpertCRAFT（B0）

每个专家的 FC1 和 FC2 分别执行 CRAFT 聚合。

```bash
python -u algorithms/expert_craft.py --dim 128 --m 200 --frac 20 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name B0
```

### ExpertFedAvg

按客户端样本量加权平均专家更新。下面的对照实验使用专家步长 0.1，若要运行全步长 FedAvg，将 `--server_lr` 改为 `1.0`。

```bash
python -u algorithms/expert_fedavg.py --dim 128 --m 200 --frac 20 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name ExpertFedAvg
```

### ExpertJointCRAFT

将同一专家的 FC1 和 FC2 合并后执行 CRAFT 聚合。

```bash
python -u algorithms/expert_joint_craft.py --dim 128 --m 200 --frac 20 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name ExpertJointCRAFT
```

## 4. 查看实验结果

默认输出目录为 `outputs/<run_name>/`。如果目录已存在，程序会自动追加 `_v2`、`_v3` 等后缀。可用 `--output_dir` 指定输出根目录。

| 文件 | 用途 |
| --- | --- |
| `config_used.yaml` | 核对本次训练实际生效的参数 |
| `partition_summary.json` | 核对客户端数据划分 |
| `results.csv` | 查看逐轮测试准确率、损失和历史最佳准确率 |
| `summary.json` | 查看最佳准确率、对应轮次和逐轮记录 |
| `manifold.csv` | 仅 HERA 输出，记录历史缓存、冲突变化、旋转角度和约束误差 |

## 5. 常用实验配置

下表列出上述启动命令生效后的配置。公共参数来自 [base.py](algorithms/base.py) 和命令行，HERA 专属参数由 [expert_manifold.py](algorithms/expert_manifold.py) 读取。

### 四种算法共用

| 项目 | 参数 | 常用值 |
| --- | --- | --- |
| 客户端总数 / 每轮参与数 | `m` / `frac` | 200 / 20（每轮抽取 10%） |
| 通信轮次 / 随机种子 | `T` / `seed` | 500 / 77 |
| 数据集 | `dataset` | CIFAR-10，官方训练集 50,000 张、测试集 10,000 张 |
| 数据划分 | `partition` / `dir_alpha` / `balance` | Dirichlet / 0.1 / 0 |
| 本地优化器 / 学习率 | SGD / `lr` | SGD / 0.005 |
| 学习率衰减 | `lr_schedule` / `lr_decay` | 每轮指数衰减，系数 0.999 |
| 本地训练轮数 / 批大小 | `E` / `bs` | 1 / 20 |
| 测试批大小 | `server_eval_bs` | 256 |
| 专家步长 / 共享步长 | `server_lr` / `shared_server_lr` | 0.1 / 1.0 |
| 共享步长策略 / 专家权重依据 | `shared_step_policy` / `expert_rho_mode` | `unified` / `sample_count` |
| 模型 / 输入尺寸 / 图像块尺寸 | `model` / `input_size` / `patch_size` | Switch ViT / 32 × 32 / 4 × 4 |
| 隐藏维度 / 层数 / 注意力头数 | `dim` / `depth` / `num_heads` | 128 / 6 / 4 |
| MoE 层 | `moe_layers` | [1, 3, 5]，对应第 2、4、6 层 |
| 每层专家数 / 路由 | `num_experts` / `top_k` | 每层 4 个，共 12 个专家，每个 token 选择 2 个 |
| 容量限制 / 丢弃 token / 负载均衡损失 | `capacity_factor` / `token_dropping` / `aux_loss_coef` | 0.0 / false / 0.0，均关闭 |

### HERA（A6）专属

| 参数 | 常用值 | 含义 |
| --- | --- | --- |
| `manifold_mode` | R5-C | 默认聚合模式 |
| `history_window` | 10 | 最多使用过去 10 轮内的历史方向 |
| `memory_decay` | 0.9 | 历史权重每过一轮乘以 0.9 |
| `max_angle` | 0.35 | 最大旋转角度，单位为弧度 |
