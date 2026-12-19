# R5–R7 专家历史方向实验

本套件共十组，R6-A 复用配置相同的 R5-B。原有 G1–G6 和 R1–R4 不受影响。

## 运行

在仓库根目录运行。默认串行执行，子进程出错时停止。也可以按 ID 单独启动。

```bash
python run_manifold.py --all --dry-run
python run_manifold.py --all
python run_manifold.py R5-C R5-D
python run_manifold.py R6-C
python run_manifold.py R7-A R7-B R7-C --seed 77 --T 500
```

统一使用 `cfgs/cifar10_switch_vit_unified.yaml`，CIFAR-10 官方划分，200 抽 20，seed 77，轮号 0–500。专家权重为 sample_count，专家步长 0.1，共享步长 1.0。输出在 `outputs/manifold_s77_T500/R5_A/` 等目录，重名追加 `_v2` 等后缀。可用 `--output-dir` 更改输出根目录。直接运行算法文件时可进一步设置参数。

```bash
python algorithms/expert_manifold.py --manifold_mode R5-C --run_name R5_C \
  --cfg cfgs/cifar10_switch_vit_unified.yaml --m 200 --frac 20 --T 500 --seed 77 \
  --server_lr 0.1 --shared_server_lr 1.0 --expert_rho_mode sample_count \
  --expert_diagnostics false --history_window 10 --memory_decay 0.9 --max_angle 0.1
```

| ID | 方法 | 主要对照 |
|---|---|---|
| R5-A | 朝缺席客户端的样本加权平均单位方向旋转 | ExpertCRAFT |
| R5-B | 最小化缺席客户端负向投影的加权平方和 | R5-A |
| R5-C | R5-B 加入时间衰减 | R5-B |
| R5-D | 复用 R5-C 的角度，改用随机切向方向 | R5-C |
| R6-B | 用实际 Top-2 配对频率联合校正每个块的四个专家 | R5-B |
| R6-C | R6-B 加入时间衰减 | R5-C、R6-B |
| R6-D | 保持单个专家激活次数，随机改变共同激活次数，保留衰减 | R6-C |
| R7-A | 将上轮实际历史分量投影到本轮零空间，球面插值 | ExpertCRAFT |
| R7-B | 主角度最小旋转传输，再做相同的球面插值 | R7-A |
| R7-C | 按子空间距离调节 R7-B 的旋转角度 | R7-B |

### R5-D 的两种运行方式

**需要逐轮、逐组复用 R5-C 实际角度时，优先串行运行 R5-C 和 R5-D。** 启动器会找到本次新生成的 R5-C 日志，自动传给后面的 R5-D。也可以使用已有日志。

```bash
python run_manifold.py R5-D --r5c-replay outputs/manifold_s77_T500/R5_C/manifold.csv
```

回放检查模式、种子、轮号、参数组和角度范围。请保持数据划分、模型及抽样配置一致。两条训练轨迹分开后，个别组可能缺少有效历史、只有一个客户端或数值检查失败。此时保留原版更新并标记 `replay_miss=1`，比较结果时报告实际匹配率。

单独启动 R5-D 且未提供文件时，它在自身当前状态下求出 R5-C 候选所接受的角度，再执行同角度的随机切向旋转。`--dry-run` 打印的是可独立执行的命令，默认采用这种方式，允许并行。两种方式均使用独立随机数生成器，不影响抽样和训练。随机对照不按真实目标二次筛选。

## 算法与实现选择

每个 FC 的权重和偏置拼接为一组。设原版更新为 $d_0=h+U^\dagger(\rho-Uh)$，$N=I-U^\dagger U$，$q=Nh$。对候选方向 $v$ 使用切向分量

$$
w=Nv-q\frac{\langle q,Nv\rangle}{\|q\|^2}.
$$

令 $\alpha$ 表示弧度。应用的更新为

$$
d=d_0+(\cos\alpha-1)q+\sin\alpha\,\|q\|\,w/\|w\|.
$$

保留原版零更新、单客户端和无历史处理。每次检查 $\|U(d-d_0)\|$ 和相对于 $d_0$ 的范数误差，两者都不能超过 $10^{-5}$。`--max_angle 0` 可关闭旋转。所有方案只调用一次框架的共享 FedAvg 和全局写回，下一轮历史为本轮实际应用的未乘步长更新。

### R5 与 R6

仅使用本轮未参与且历史年龄在 1–10 轮的客户端。默认时间衰减为 $0.9^{\mathrm{age}}$，仅对 R5-C/D、R6-C/D 生效。乘客户端样本量后在候选集合内归一化。R5 按组保存最近一次非零方向。R6 使用同一次访问的专家更新与配对统计，未更新的组在该次联合评分中贡献为零。

R5-B/C 对历史单位方向 $u_i$ 的分数为 $s_i=\langle u_i,d\rangle$，最小化 $\sum_i w_i\min(s_i,0)^2$。R5-A 最大化加权平均分数。每轮做一步切空间优化，从 0.1 弧度开始最多减半五次。无改进则回退。

R6 在每个 MoE 块内联合处理 8 个 FC 组。对每个无序专家对 $p$，把两位专家的 FC1、FC2 共 4 组历史更新 $g_{i,j}$ 的联合投影作为代理分数。令 $\pi_{i,p}$ 为该客户端训练时全体 token 中的配对频率。

$$
s_{i,p}=\frac{\sum_{j\in p}\langle g_{i,j},d_j\rangle}
{\sqrt{\sum_{j\in p}\|g_{i,j}\|^2}},
\qquad L=\sum_{i,p}w_i\pi_{i,p}\min(s_{i,p},0)^2.
$$

分母为零时分数记零。该分数使用客户端整组参数增量，未按 token 拆分梯度。用乘积流形上每个分量的切向梯度和半径计算角速度，按最大角速度统一限幅。整个块共同回溯、共同验收。统计实际路由选出的 01、02、03、12、13、23 六对。R6-D 随机重新分配三种互不相交的双边组合 (01,23)、(02,13)、(03,12)，保持四个专家各自的边际计数。若边际计数只允许一种配对表，则原样保留。

R5/R6 在 CPU 按客户端缓存 FP16 单位方向，默认 200 个客户端合计约 2.35 GiB **每个进程**，另存更新范数与轮次。超出窗口的数据只用于回访诊断。R6 逐块在训练设备上处理历史，比 R5 需要更多显存。R6 通过本地上传的 state_dict 附加属性传递每客户端每轮 18 个整数，实际部署需单独传输这些计数。模型参数和本地损失保持原样。

### R7

保存上一轮的行空间正交基和实际应用的零空间分量。用薄 QR 及小矩阵 SVD 得到数值秩和主角度。两轮非零秩相等时，R7-B/C 使用主平面内最小旋转将旧零空间向量传输到新零空间。R7-A 直接做欧氏投影。向目标方向沿最短球面弧插值，角度上限为 0.1。R7-C 再将受限角度乘以 $4D(1-D)$，其中 $D=\sqrt{\mathrm{mean}(\sin^2\theta_j)}$。秩变化、无前轮历史及退化目标保留原更新。R7 不构造参数维度的方阵，也不缓存逐客户端方向。

## 诊断与核验

- `manifold.csv` 每轮每个 FC 一行，默认 12,024 行。检查 `status`、`rotation_angle`、`history_retained_cosine`、`projection_drift`、`norm_error` 和 `cached`。R5 记录 `conflict_before/after`。R6 记录 `pair_conflict_before/after` 和 `pair_shuffle_rate`，同一块的 8 行共享这些值。R7 记录 `rank`、`grassmann_distance`。无对应值时留空。
- `manifold_rounds.csv` 的 `fallback_rate` 是当轮未执行旋转的组占比，包括冷启动、无冲突和数值回退。另有回放未匹配数与回访余弦均值。
- R5/R6 的 `history_returns.csv` 在出现有效回访时写入。每行记录客户端、参数组、实际间隔 `history_age` 与新旧有效方向的 `history_return_cosine`。可按 1、2–3、4–5、6–10、11–20、20 轮以上分组统计。
- 用 `results.csv` 的 451–500 轮与 401–500 轮计算 Last50、Last100。核对 `summary.json` 中的初始化和分区摘要以及客户端序列。单种子用于初筛，结论需配对多种子复验。

CPU 回归测试无需下载 CIFAR-10。

```bash
python tests/test_expert_manifold.py
```
