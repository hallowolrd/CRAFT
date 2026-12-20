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

`expert_manifold.py` 缓存缺席客户端最近一次有效的专家方向，使用最近 10 轮的历史。R5-B 按样本量加权，R5-C 再乘以 0.9 的历史轮龄次方，随后归一化。直接调用时指定 `--manifold_mode R5-C` 或 `--manifold_mode R5-B`。可调参数为 `--history_window`、`--memory_decay`（R5-B 固定为 1）和 `--max_angle`（默认 0.1 弧度）。

`manifold_ops.py` 在当前客户端更新的零空间内旋转历史分量。R5-B 和 R5-C 只有负冲突损失下降且投影和范数误差均不超过 1e-5 时才接受旋转，否则回退到 CRAFT。

默认结果写入 `outputs/manifold_s77_T500/` 下各自的运行目录。对比 `results.csv` 前，先用 `config_used.yaml`、`summary.json` 和每轮客户端记录核对参数、初始化指纹、数据划分和采样顺序。

`manifold.csv` 每轮每个专家参数组一行。检查 `status`、`rotation_angle`、`conflict_before`、`conflict_after`、`projection_drift` 和 `norm_error`。冲突指标衡量历史方向的一致性，实际准确率以测试结果为准。

## manifold14 实验

用已有 A5（R5-C，0.30 弧度，窗口 10，衰减 0.9）作参照。本批固定 200 个客户端、每轮 20 个、专家步长 0.1、共享步长 1.0。默认 seed 77、T=500，写入 `outputs/manifold14_s77_T500/`。不含 D5。

| 编号 | 模式 | 最大角度或回放来源 | 窗口 | 衰减 |
| --- | --- | --- | --- | --- |
| A6、A7、A8、A9、A10 | R5-C | 0.35、0.40、0.45、0.50、0.60 | 10 | 0.9 |
| L1、L2、L3、L4、L5 | R5-C | 0.30 | 1、2、3、5、20 | 0.9 |
| D1 | R5-B | 0.30 | 10 | 1.0 |
| D2 | 历史平均方向 | 0.30 | 10 | 0.9 |
| D3 | 随机切向量 | A5 实际角度 | 10 | 0.9，仅诊断 |
| D4 | 欧氏切线更新 | A5 实际角度 | 10 | 0.9 |

以下命令分别用于预览、选跑和整批顺序执行。选跑和整批执行按需二选一，避免重复训练。`--all` 仍只运行原来的 R5-B 和 R5-C。

```bash
python run_manifold.py --suite manifold14 --dry-run
python run_manifold.py A6 L1 D1 D2
python run_manifold.py --suite manifold14 --angle-replay outputs/manifold12_s77_T500/A5/manifold.csv
```

D3、D4 默认读取上例中的 A5 日志，路径随 seed 和 T 调整。也可用 `--angle-replay` 指向已解压的文件。请核对原始 A5 的配置、数据划分和初始模型。预览只打印命令。正式启动包含回放的批次前检查 CSV 的模式、种子、角度范围和轮次与参数组的唯一完整覆盖。默认配置需要 501 × 24 条记录。直接调用 `expert_manifold.py` 时 D3、D4 需显式传入回放路径及 `--max_angle 0.30`。

- D2 使用样本量和时间加权的历史平均方向，回溯要求加权平均内积增加并满足投影、范数约束。负冲突损失只用于观测。
- D3 使用独立随机数生成器，按种子、轮次和参数组确定随机切向量。D3、D4 不按冲突损失重新筛选角度。
- D4 沿负冲突的单位切向量直线移动，步长为历史分量范数乘以实际角度的正切。仅约束当前投影，允许历史分量范数乘以角度的正割。该对照检验固定范数的影响。
- 回放匹配的是角度。模型轨迹分化后，两组的切向量和历史半径可能不同。若目标角度无法实现则保留 CRAFT 更新，并以 `replay_miss` 标记。

## 动态缓存和统计口径

每个专家 FC 参数组仅保存各客户端最近一次有效方向。当前轮为 t 时先释放年龄超过窗口 W 的方向，再写入本轮非零方向。零更新不刷新时间。年龄等于 W 的历史仍有效，计算时排除当前客户端，按客户端 ID 升序读取。CPU FP16 行独立存储，缓存占用随有效记录数变化，释放张量后进程 RSS 可能不会立即下降。

`manifold.csv` 中 `cache_entries`、`cache_bytes` 和 `expired_entries` 分别统计每组本轮写入后的在存行数、方向张量字节数和本轮过期行数。按轮求和可得全模型缓存统计。`cached` 表示参与历史计算的缺席客户端数。`requested_angle` 记录角度上限或回放目标，`rotation_angle` 是实际角度。`backtracking_steps` 为角度减半次数，不适用时留空。`aggregation_time_s` 为整轮服务器聚合秒数（CUDA 同步，含共享参数聚合，不含 CSV 写入），同轮各行重复，只取一次。

## manifold11 实验

```bash
python run_manifold.py --suite manifold11 --dry-run
python run_manifold.py S3 S4 M2 M3
python run_manifold.py --suite manifold11
```

依次为预览、选跑和整批顺序执行。后两条按需选择，避免重复训练。默认 200 抽 20，T=500，seed=77，输出到 `outputs/manifold11_s77_T500/`。本批无需角度回放。原 `--all` 和 `--suite manifold14` 保持原有范围。

| 编号 | 模式 | 最大角度 | 窗口 | 衰减 |
|---|---|---:|---:|---:|
| S1、S2、S3、S5、S7 | R5-B | 0.35 | 1、2、3、5、10 | 1.0 |
| S4 | R5-C | 0.35 | 3 | 0.9 |
| S6 | R5-B | 0.45 | 3 | 1.0 |
| M1～M4 | 各自同名 | 0.35 | 10 | 0.9 |

M5 复用 A6。M1 直接沿历史负冲突下降方向移动，M2 先投影到当前客户端零空间，M3 沿球面切向量直线移动，M4 在 M2 后把历史分量归一化至原长度。M1 允许投影和范数改变，M2、M3 只约束投影，M4 同时约束二者。四组均要求负冲突严格下降，未接受则回退。与已有实现一样，当历史半径为零或有效更新不足两个时跳过修正。

候选角度 a 从上限开始最多减半 5 次，对应候选位移 2‖q‖sin(a/2)。M4 归一化后位移可能变化。各组独立回溯，实际修正距离未必相同。M1～M4 的 `requested_angle` 和 `accepted_budget_angle` 表示初始和接受的预算角度，`rotation_angle` 表示零空间历史分量实际夹角（分量消失时留空），`correction_norm` 为相对 CRAFT 的实际位移长度。统计满预算比例时请使用预算角度。
