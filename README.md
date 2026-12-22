# HERA 项目启动指南

在 `manifold` 分支运行图像和文本分类联邦实验。主方法是 HERA（A6 / R5-C）。所有训练命令均在仓库根目录执行，无需额外的 YAML 配置文件。

Switch ViT 和 Switch Transformer 的默认隐藏维度为 128，FFN 隐藏维度为 512。复现原有实验时，指定 `--dim 256`，并用不同的 `--run_name` 区分结果，例如 `A6_d256`。同一组算法对比请保持维度一致，运行后可在 `config_used.yaml` 中核对 `dim`。

## 1. 准备环境

首次获取项目时执行以下命令。已有本地仓库时，直接进入项目根目录并切换到 `manifold` 分支。

```bash
git clone --branch manifold --single-branch https://github.com/hallowolrd/CRAFT.git
cd CRAFT
```

使用 Python 3.10 或更高版本。先安装与本机 CUDA 环境匹配的 PyTorch 和 torchvision，再安装其余依赖并检查 GPU 是否可用。

```bash
python -m pip install numpy Pillow pytz omegaconf pytest tokenizers==0.22.2 pyarrow
python -c "import torch, torchvision; print('CUDA available:', torch.cuda.is_available())"
```

训练默认使用 CUDA。首次运行会自动下载所选数据集到 `dataset/`，已有完整数据时会复用本地缓存。可先运行 CPU 测试检查环境和启动参数，无需下载数据。

```bash
python -m pytest -q tests
```

## 2. 启动 HERA（A6）

从下面选择一条命令。只需指定数据集，程序会选择模型、客户端数量、优化器和学习率。命令中的 `--shared_server_lr 1.0` 保证共享步长统一。省略 `--dataset` 时仍运行 CIFAR-10。

```bash
python -u algorithms/expert_manifold.py --dataset cifar10 --shared_server_lr 1.0 --run_name A6
python -u algorithms/expert_manifold.py --dataset cifar100 --shared_server_lr 1.0 --run_name A6_cifar100
python -u algorithms/expert_manifold.py --dataset agnews --shared_server_lr 1.0 --run_name A6_agnews
python -u algorithms/expert_manifold.py --dataset sst2 --shared_server_lr 1.0 --run_name A6_sst2
python -u algorithms/expert_manifold.py --dataset sst5 --shared_server_lr 1.0 --run_name A6_sst5
```

### 数据集默认配置

| 数据集 | 模型 | 训练 / 测试 | 最大 Token 数 | 客户端 / 每轮 | 每人最少样本 | 本地优化器 / 初始学习率 |
| --- | --- | --- | ---: | --- | ---: | --- |
| CIFAR-10 | switch_vit | 50,000 / 10,000 | 65 | 200 / 20 | 20 | SGD / 0.005 |
| CIFAR-100 | switch_vit | 50,000 / 10,000 | 65 | 200 / 20 | 20 | SGD / 0.005 |
| AG News | switch_transformer | 120,000 / 7,600 | 128 | 200 / 20 | 20 | AdamW / 0.0003 |
| SST-2 | switch_transformer | 67,349 / 872 | 64 | 100 / 10 | 5 | AdamW / 0.0003 |
| SST-5 | switch_transformer | 9,645 / 2,210 | 64 | 100 / 10 | 5 | AdamW / 0.0003 |

- 仅划分训练集，服务器按原有流程每轮评估测试集。CIFAR-100 使用 100 个细分类别。
- [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) 将新闻标题和描述用空格拼接。SST-5 使用 [Stanford 完整句子划分的文本镜像](https://github.com/harvardnlp/sent-conv-torch/tree/master/data)，先将 8,544 条 train 和 1,101 条 dev 合并，再将全部 9,645 条样本划分给客户端。服务器仅使用原始 test 的 2,210 条样本评估。
- `sst2` 使用 [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue/tree/main/sst2)，需要 pyarrow。全部 67,349 条 train 样本分配给客户端，不另划验证集。服务器使用 872 条 validation 样本评估，不下载隐藏标签的 test。日志中的测试准确率对应 GLUE SST-2 dev accuracy。建议报告预先指定轮次的结果，避免按评估集最高分选轮次。
- 使用 [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) 的 WordPiece 分词器，模型参数随机初始化。最大长度含 CLS 与 SEP，超长文本保留 SEP。批内动态补齐，注意力屏蔽补齐键，路由和专家统计跳过补齐位置。用 CLS 表示分类。
- 文本文件与分词器缓存在 `dataset/text/`，加载时校验文件摘要。可通过 `--dataset_root` 指定缓存根目录。首次下载需要访问 GitHub 原始文件和 Hugging Face。仅训练图像时可省略 tokenizers 依赖。
- 可用 `--m`、`--frac`、`--min_samples`、`--max_length`、`--optimizer`、`--lr`、`--weight_decay` 覆盖预设。AdamW 默认权重衰减 0.01，SGD 默认 0。每次客户端局部训练重新创建优化器。文本的优化器、学习率为预实验候选值。
- `--T 500` 沿用历史计数方式，轮次编号从 0 到 500，包含第 0 轮更新。用 `--T 0` 可跑一次更新和评估。

### 路由加权的当前轮对齐与历史冲突优化（E2、E3）

```bash
python -u algorithms/expert_e2.py --dataset cifar10 --shared_server_lr 1.0
python -u algorithms/expert_e3.py --dataset cifar10 --shared_server_lr 1.0
```

E2 分别优化 FC1、FC2（默认 24 组）。E3 将同一专家的 FC1、FC2 权重和偏置拼接，联合对齐并在同一个球面上修正（默认 12 组）。两者的共享参数均采用样本量加权 FedAvg。客户端对每个专家累加实际选中 token 的原始 softmax 权重，随更新上传。当前轮对齐目标按对应专家的路由量在非零更新客户端间归一化，若总量为零则使用均匀权重。配置中的 `effective_expert_rho_mode=route_mass` 标识此版本。服务器用历史方向对应的路由权重总和乘以时间衰减系数的轮龄次幂，再在有效历史客户端间归一化。默认窗口 10 轮，衰减系数 0.9，最大角度 0.35 弧度。无有效历史权重时跳过修正。

### 按专家路由次数加权（E4）

```bash
python -u algorithms/expert_e4.py --dataset cifar10 --shared_server_lr 1.0
```

E4 沿用 E3 的完整专家分组。当前轮对齐和历史冲突加权均使用各客户端对该专家的 token 派发次数（`effective_expert_rho_mode=activation_count`）。每个有效 token 给 Top-2 选中的两个专家各贡献 1 次。历史次数仍按轮龄衰减，模型前向传播仍使用原始门控权重。共享参数继续按样本量聚合。

## 3. 启动对比实验

以下为 CIFAR-10 示例。其他数据集直接替换 `--dataset` 和 `--run_name`，保留相同的聚合步长。请保留 `--shared_server_lr 1.0`，该参数会启用统一的共享步长，确保四种算法对路由器和其他共享参数采用相同的按样本量加权的 FedAvg 更新。

### ExpertCRAFT（B0）

每个专家的 FC1 和 FC2 分别执行 CRAFT 聚合。

```bash
python -u algorithms/expert_craft.py --dataset cifar10 --dim 128 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name B0
```

### ExpertFedAvg

按客户端样本量加权平均专家更新。下面的对照实验使用专家步长 0.1，若要运行全步长 FedAvg，将 `--server_lr` 改为 `1.0`。

```bash
python -u algorithms/expert_fedavg.py --dataset cifar10 --dim 128 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name ExpertFedAvg
```

### ExpertJointCRAFT

将同一专家的 FC1 和 FC2 合并后执行 CRAFT 聚合。

```bash
python -u algorithms/expert_joint_craft.py --dataset cifar10 --dim 128 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name ExpertJointCRAFT
```

## 4. 查看实验结果

默认输出目录为 `outputs/<run_name>/`。如果目录已存在，程序会自动追加 `_v2`、`_v3` 等后缀。可用 `--output_dir` 指定输出根目录。

| 文件 | 用途 |
| --- | --- |
| `config_used.yaml` | 核对本次训练参数及文本分词长度、截断条数（length_stats） |
| `partition_summary.json` | 核对客户端数据划分 |
| `results.csv` | 查看逐轮测试准确率、损失和历史最佳准确率 |
| `summary.json` | 查看最佳准确率、对应轮次和逐轮记录 |
| `manifold.csv` | 仅 HERA 输出，记录历史缓存、冲突变化、旋转角度和约束误差 |

## 5. 常用实验配置

下表列出上述启动命令生效后的配置。公共参数来自 [base.py](algorithms/base.py) 和命令行，HERA 专属参数由 [expert_manifold.py](algorithms/expert_manifold.py) 读取。

### CIFAR-10 四种算法共用（其他任务差异见第 2 节）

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
| `history_window` | 10 | 最多使用过去 10 轮内的历史方向 |
| `memory_decay` | 0.9 | 历史权重每过一轮乘以 0.9 |
| `max_angle` | 0.35 | 最大旋转角度，单位为弧度 |
