# HERA 项目启动指南

在 `acg` 分支运行图像和文本分类联邦实验。主方法是 HERA（E7）。所有训练命令均在仓库根目录执行，无需额外的 YAML 配置文件。

Switch ViT 和 Switch-Small-8 的默认隐藏维度为 128，FFN 隐藏维度为 512。复现原有实验时，指定 `--dim 256`，并用不同的 `--run_name` 区分结果，例如 `E7_d256`。同一组算法对比请保持维度一致，运行后可在 `config_used.yaml` 中核对 `dim`。

## 1. 准备环境

首次获取项目时执行以下命令。已有本地仓库时，直接进入项目根目录并切换到 `acg` 分支。

```bash
git clone --branch acg --single-branch https://github.com/hallowolrd/CRAFT.git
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

## 2. 启动 HERA（E7）

从下面选择一条命令。只需指定数据集，程序会选择模型、客户端数量、优化器和学习率。命令中的 `--shared_server_lr 1.0` 保证共享步长统一。省略 `--dataset` 时仍运行 CIFAR-10。

```bash
python -u algorithms/expert_manifold.py --dataset cifar10 --shared_server_lr 1.0 --run_name E7
python -u algorithms/expert_manifold.py --dataset cifar100 --shared_server_lr 1.0 --run_name E7_cifar100
python -u algorithms/expert_manifold.py --dataset cinic10 --shared_server_lr 1.0 --run_name E7_cinic10
python -u algorithms/expert_manifold.py --dataset agnews --shared_server_lr 1.0 --run_name E7_agnews
python -u algorithms/expert_manifold.py --dataset sst2 --shared_server_lr 1.0 --run_name E7_sst2
python -u algorithms/expert_manifold.py --dataset sst5 --shared_server_lr 1.0 --run_name E7_sst5
python -u algorithms/expert_manifold.py --dataset obqa --shared_server_lr 1.0 --run_name E7_obqa
python -u algorithms/expert_manifold.py --dataset wic --shared_server_lr 1.0 --run_name E7_wic
python -u algorithms/expert_manifold.py --dataset boolq --shared_server_lr 1.0 --run_name E7_boolq
python -u algorithms/expert_manifold.py --dataset snips --shared_server_lr 1.0 --run_name E7_snips
python -u algorithms/expert_manifold.py --dataset emotion --shared_server_lr 1.0 --run_name E7_emotion
python -u algorithms/expert_manifold.py --dataset trec6 --shared_server_lr 1.0 --run_name E7_trec6
python -u algorithms/expert_manifold.py --dataset subj --shared_server_lr 1.0 --run_name E7_subj
```

### 数据集默认配置

| 数据集 | 模型 | 训练 / 评估 | 最大 Token 数 | 客户端 / 每轮 | 每人最少样本 | 本地优化器 / 初始学习率 |
| --- | --- | --- | ---: | --- | ---: | --- |
| CIFAR-10 | switch_vit | 50,000 / 10,000 | 65 | 200 / 20 | 20 | SGD / 0.005 |
| CINIC-10 | switch_vit | 180,000 / 90,000 | 65 | 200 / 20 | 20 | SGD / 0.005 |
| CIFAR-100 | switch_vit | 50,000 / 10,000 | 65 | 200 / 20 | 20 | SGD / 0.005 |
| AG News | switch_transformer | 120,000 / 7,600 | 128 | 200 / 20 | 20 | SGD / 0.005 |
| SST-2 | switch_transformer | 67,349 / 872 | 64 | 200 / 20 | 5 | SGD / 0.005 |
| SST-5 | switch_transformer | 9,645 / 2,210 | 64 | 200 / 20 | 5 | SGD / 0.005 |
| OpenBookQA | switch_transformer | 5,457 / 500 | 128 / 选项 | 200 / 20 | 5 | SGD / 0.005 |
| WiC | switch_transformer | 5,428 / 638 | 128 | 200 / 20 | 5 | SGD / 0.005 |
| BoolQ | switch_transformer | 9,427 / 3,270 | 256 | 200 / 20 | 5 | SGD / 0.005 |
| SNIPS | switch_transformer | 13,784 / 700 | 64 | 200 / 20 | 5 | SGD / 0.005 |
| Emotion | switch_transformer | 18,000 / 2,000 | 64 | 200 / 20 | 5 | SGD / 0.005 |
| TREC-6 | switch_transformer | 5,452 / 500 | 64 | 200 / 20 | 5 | SGD / 0.005 |
| SUBJ | switch_transformer | 8,000 / 2,000 | 64 | 200 / 20 | 5 | SGD / 0.005 |

- 新增的四个单文本任务均使用独立 test 评估。训练样本来源记录在 `config_used.yaml` 的 `train_splits` 中。
  - [SNIPS](https://github.com/monologg/JointBERT/tree/master/data/snips) 仅用意图分类的 7 个标签，逐行对齐 `seq.in` 和 `label`。合并 train（13,084）和 dev（700）。
  - [Emotion](https://huggingface.co/datasets/dair-ai/emotion/tree/main/split) 采用 6 类 split 版本，合并 train（16,000）和 validation（2,000），需要 pyarrow。
  - [TREC-6](https://cogcomp.seas.upenn.edu/Data/QA/QC/) 接受 `trec6`、`trec-6` 或 `trec`。仅取冒号前的粗类别，输入中去除完整标签。
  - [SUBJ](https://huggingface.co/datasets/SetFit/subj) 使用 SetFit 固定的 8,000 / 2,000 划分，0 为客观，1 为主观。
- 仅划分训练集，服务器按原有流程每轮评估测试集。CIFAR-100 使用 100 个细分类别。
- [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) 将新闻标题和描述用空格拼接。SST-5 使用 [Stanford 完整句子划分的文本镜像](https://github.com/harvardnlp/sent-conv-torch/tree/master/data)，先将 8,544 条 train 和 1,101 条 dev 合并，再将全部 9,645 条样本划分给客户端。服务器仅使用原始 test 的 2,210 条样本评估。
- `sst2` 使用 [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue/tree/main/sst2)，需要 pyarrow。全部 67,349 条 train 样本分配给客户端，不另划验证集。服务器使用 872 条 validation 样本评估，不下载隐藏标签的 test。日志中的测试准确率对应 GLUE SST-2 dev accuracy。建议报告预先指定轮次的结果，避免按评估集最高分选轮次。
- 使用 [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) 的 WordPiece 分词器，模型参数随机初始化。最大长度含 CLS 与 SEP，超长文本保留 SEP。批内动态补齐，注意力屏蔽补齐键，路由和专家统计跳过补齐位置。默认对所有有效位置（含特殊符号）取平均。
- 文本文件与分词器缓存在 `dataset/text/`，加载时校验文件摘要。可通过 `--dataset_root` 指定缓存根目录。首次下载按任务访问 Hugging Face、GitHub、jsDelivr 或 CogComp。仅训练图像时可省略 tokenizers 依赖。
- 可用 `--m`、`--frac`、`--min_samples`、`--max_length`、`--optimizer`、`--lr`、`--weight_decay` 覆盖预设。所有数据集默认使用 SGD，初始学习率 0.005，权重衰减 0，按轮指数衰减（系数 0.999）。显式选择 AdamW 时，初始学习率默认 0.0003，权重衰减默认 0.01。每次客户端局部训练重新创建优化器。
- `--T 500` 沿用历史计数方式，轮次编号从 0 到 500，包含第 0 轮更新。用 `--T 0` 可跑一次更新和评估。

### 按通信轮次调整本地学习率

默认沿用指数衰减（`--lr_schedule exp`，`lr_decay=0.999`）。在原命令后追加 `--lr_schedule cosine --lr_min 0.0005` 即可启用无重启的余弦退火。命令行优先于 YAML。余弦模式忽略 `lr_decay`，最低学习率默认 0，须满足 `0 <= lr_min <= lr`。同一轮所有客户端使用相同的本地学习率，服务器步长独立设置。

```bash
python -u algorithms/expert_manifold.py --dataset sst2 --text_arch small8 --m 200 --frac 20 --optimizer sgd --lr 0.005 --lr_schedule cosine --lr_min 0.0005 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name sst2_E7_cosineA_s77
```

此例第 0、250、500 轮学习率依次为 0.005、0.00275、0.0005。可在 `results.csv` 最后一列 `lr` 及 `summary.json` 的逐轮记录中核对。

### SwitchViT-Small-8 可选图像模型

CIFAR-10、CIFAR-100、CINIC-10 默认使用 `switch_vit`（每层 8 个专家，Top-1，CLS 分类）。复现旧版路由时，在 YAML 中设置 `num_experts: 4` 和 `top_k: 2`。五种算法均可通过 `--model switch_vit_small8` 或 YAML 的 `model: switch_vit_small8` 选择新模型。请使用独立的运行名和新模型权重。

```bash
python -u algorithms/expert_manifold.py --dataset cifar10 --model switch_vit_small8 --dim 128 --server_lr 0.1 --shared_server_lr 1.0 --run_name E7_cifar10_vit_small8_s77
```

- 用步长为 4 的 4×4 卷积把 32×32 图像映射为 64 个图像块，按行展开，使用与文本编码器相同的一维相对位置偏置。所有块经最终 RMSNorm 后平均池化分类，无 CLS。
- 默认 6 层、隐藏维度 128、4 头、FFN 维度 512。第 2、4、6 层各有 8 个专家，每块仅路由到一个专家，保留原始门控概率。使用无偏置 ReLU FFN、Dropout 0.1 和负载均衡损失系数 0.01。E7 仅使用任务梯度统计路由权重。
- CIFAR-10 模型共 3,944,586 个参数，其中 3,145,728 个为专家参数。E7 分别聚合 24 个专家的 FC1 与 FC2，共 48 组。

### Switch-Small-8 文本编码器

文本任务统一使用 Switch-Small-8，原命令中的 `--text_arch small8` 可保留或省略。建议使用 PyTorch 2.6 或更高版本。该轻量分类编码器参考 Switch-Base-8，随机初始化，无 Decoder。旧版文本实验可在提交 [57ace77](https://github.com/hallowolrd/CRAFT/tree/57ace7707578d88769ff14f0cb92dcb36463d24d) 上复现。

- 6 层、隐藏维度 128、4 个注意力头、FFN 维度 512。第 2、4、6 层各有 8 个专家。采用 RMSNorm、共享双向相对位置偏置（32 桶）、缩放点积注意力、无偏置 ReLU FFN、Dropout 0.1。
- 每个有效 token 在每个稀疏层分派一次，保留 FP32 Router 的原始 Top-1 softmax 概率，无容量限制。每层负载均衡损失为 8 乘以专家分派比例与平均概率的内积。
- 本地目标为任务交叉熵加上 `--aux_loss_coef`（默认 0.01）乘以三层均衡损失的均值。设为 0 可关闭。E7 只统计任务梯度，优化器使用两项梯度之和。日志中 `avg_train_aux_loss` 已乘系数，分层值为未乘系数的原始损失。服务器评估只用任务损失。

以 SST-2 为例，以下命令采用相同的共享参数步长，专家步长沿用各方法的设置。

```bash
python -u algorithms/expert_manifold.py --dataset sst2 --text_arch small8 --server_lr 0.1 --shared_server_lr 1.0 --run_name sst2_small8_E7
python -u algorithms/expert_craft.py --dataset sst2 --text_arch small8 --server_lr 0.1 --shared_server_lr 1.0 --run_name sst2_small8_CRAFT
python -u algorithms/expert_fedavg.py --dataset sst2 --text_arch small8 --server_lr 1.0 --shared_server_lr 1.0 --run_name sst2_small8_FedAvg
```

### CINIC-10

- 使用 [爱丁堡大学发布的 CINIC-10](https://doi.org/10.7488/ds/2448)。首次运行自动下载并校验 `CINIC-10.tar.gz`，解压至 `dataset/CINIC-10/`。并行跑多组实验前建议先准备一次缓存。
- 离线运行时将原始压缩包放在 `--dataset_root` 指定的目录下，或直接将该参数指向包含 `train/`、`valid/`、`test/` 的解压目录。每个子集含 10 个类别目录，每类 9,000 张 PNG。
- 合并 train 和 valid 后再按实验配置划分客户端，test 只在服务器评估。默认 `--partition dir --dir_alpha 0.1 --m 200 --frac 20`。训练采用随机裁剪和水平翻转，训练和测试均使用 [CINIC-10 官方归一化参数](https://github.com/BayesWatch/cinic-10)。

### OpenBookQA、WiC 和 BoolQ

这三项任务都需要 `pyarrow` 和 `tokenizers`。首次加载将下载训练集与带标签的评估集，分目录缓存到 `dataset/text/` 并校验 SHA-256。按实验配置划分客户端，默认 `--partition dir --dir_alpha 0.1 --m 200 --frac 20`，支持 YAML 和命令行覆盖。每个样本对应一个标签，损失使用交叉熵，评估指标为准确率。

- [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) 使用 main 版，先合并 train（4,957 题）和 validation（500 题），再进行客户端划分。服务器使用 test（500 题），不引入额外知识。支持 `obqa` 和 `openbookqa`。题干与四个选项分别配对编码，共享一个标量打分头，得分最高的选项为预测答案。划分、批大小和 E7 梯度统计的批均值补偿均按题计数，长度统计按题干与选项对计数。Dirichlet 标签对应正确选项位置，不能解释为题目主题偏斜。
- [SuperGLUE](https://huggingface.co/datasets/aps/super_glue) 的 WiC 和 BoolQ 官方 test 标签均为 -1，因此用 train 训练，validation 作为服务器测试集。结果文件里的 test 指标对应验证集，默认按标签做 Dirichlet 划分，α = 0.1。可用 `--partition iid` 切换。
- WiC 用原始字符偏移在两个句子中分别标出目标词，使用词表中的 `[unused0]` 和 `[unused1]` 包围目标，超长时保留两个目标及附近上下文。BoolQ 将问题置于文章之前，优先截断文章尾部。各段以 `[SEP]` 分隔。可用 `--max_length` 调整输入长度，查看配置中的 `length_stats` 核对截断数量。

### E7 的专家聚合

直接运行 `python -u algorithms/expert_manifold.py` 即使用原 E7 默认配置。无需指定变体。算法标识沿用 `expert_e7`，默认结果保存在 `outputs/expert_e7/`，重名自动追加版本号。

- 客户端在反向传播时累计每个专家的任务梯度强度，即选中的原始门控概率乘以 MoE 组合输出处的任务梯度 L2 范数，再乘实际批大小以抵消交叉熵的批均值缩放。配置中可核对 `effective_expert_rho_mode=gradient_route_mass`。
- 每个专家的 FC1 和 FC2 分开聚合，三个模型按默认配置均为 48 组。当前对齐只在非零更新之间归一化任务梯度强度，总量为零时均匀分配。共享参数继续按样本量加权。
- 仅使用本轮未参与且窗口内有有效方向的客户端。历史权重取记录该方向时的任务梯度强度，按轮龄衰减后归一化。本轮参与但 FC 更新为零的客户端仍排除在历史修正之外。
- 服务器保持当前投影与初始更新范数，沿各 FC 的球面回溯以降低历史冲突。有效更新不足两个或没有可用历史时跳过旋转。

## 3. 启动对比实验

以下为 CIFAR-10 示例。其他数据集直接替换 `--dataset` 和 `--run_name`，保留相同的聚合步长。请保留 `--shared_server_lr 1.0`，该参数会启用统一的共享步长，确保 HERA、ExpertCRAFT、ExpertFedAvg 和 ExpertJointCRAFT对路由器和其他共享参数采用相同的按样本量加权的 FedAvg 更新。

### ExpertCRAFT

每个专家的 FC1 和 FC2 分别执行 CRAFT 聚合。

```bash
python -u algorithms/expert_craft.py --dataset cifar10 --dim 128 --T 500 --seed 77 --server_lr 0.1 --shared_server_lr 1.0 --run_name ExpertCRAFT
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

### ExpertSemanticBias（完整 FedACG + 历史语义偏差修正）

```bash
python -u algorithms/expert_semantic_bias.py --dataset cifar10 --dim 128 --T 500 --seed 77 --server_lr 1.0 --shared_server_lr 1.0 --run_name ExpertSemanticBias
```

可替换为上表任一数据集。该基线沿用本仓库的模型、数据划分、本地优化器和辅助损失设置。按照 [FedACG 源分支](https://github.com/linwen81825-coder/FedACG/tree/93ef5a8882bcea19de4779cecd2aeaa21c4a057a) 的等权模式，所有参数使用动量前瞻（0.85）和相对前瞻模型的平方距离正则（0.001）。共享参数和专家参数均按参与客户端等权平均，步长固定为 1.0。该实验比较完整训练方法，无法单独归因于专家修正。

每个专家合并全部参数独立回归。默认 Top-1 统计使用原始门控权重，切换到 Top-2 时使用选中门控归一化权重，最后一个 CLS 池化块只统计首 token。SwitchViT-Small-8 按原始 Top-1 门控统计全部图像块，文本 Small8 按实际 Top-1 门控统计所有非填充 token，OBQA 的四个选项沿用所属问题的答案标签。零路由客户端保留在等权分母中，跳过该专家的回归观测。

累积 10 个有类别分布差异的历史轮次后，用此前的统计量计算修正，再纳入当前轮。衰减为 0.95，岭系数为 0.001，强度为 1.0，修正范数上限为原始专家平均更新范数的 50%。参数与动量使用相同的修正。类别直方图由客户端额外上传，历史回归统计保存在服务器 CPU 内存中。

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

公共参数在 [base.py](algorithms/base.py) 中定义。配置优先级从高到低为显式命令行参数、YAML、算法预设、数据集预设、公共默认值。算法入口决定算法名。用对应脚本的 `--help` 查看可用参数，用 `config_used.yaml` 核对实际配置。

- [HERA（E7）](algorithms/expert_manifold.py) 的 `ALGORITHM_DEFAULTS` 定义 `history_window`、`memory_decay` 和 `max_angle`。
- [ExpertSemanticBias](algorithms/expert_semantic_bias.py) 的 `ALGORITHM_DEFAULTS` 定义 `acg_beta`、`acg_prox`、`semantic_decay`、`semantic_ridge`、`semantic_warmup`、`semantic_strength` 和 `semantic_max_ratio`，并设置该算法要求的等权聚合和单位步长。以上七项均可在对应入口通过同名命令行选项或 YAML 设置。
- ExpertFedAvg、ExpertCRAFT 和 ExpertJointCRAFT 沿用公共配置。

复现旧 E7 实验时请注意，过去仅在 YAML 中设置的 E7 专属值会被命令行解析器的默认值覆盖。现在 YAML 值生效。若需复现旧行为，按旧实验的实际记录显式指定参数，例如 `--history_window 10 --memory_decay 0.9 --max_angle 0.35`。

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
| 每层专家数 / 路由 | `num_experts` / `top_k` | 每层 8 个，共 24 个专家，每个 token 选择 1 个 |
| 容量限制 / 丢弃 token / 负载均衡损失 | `capacity_factor` / `token_dropping` / `aux_loss_coef` | 0.0 / false / 0.0，均关闭 |

### HERA（E7）专属

| 参数 | 常用值 | 含义 |
| --- | --- | --- |
| `history_window` | 10 | 最多使用过去 10 轮内的历史方向 |
| `memory_decay` | 0.9 | 历史权重每过一轮乘以 0.9 |
| `max_angle` | 0.35 | 最大旋转角度，单位为弧度 |
