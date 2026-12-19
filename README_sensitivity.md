# S、A、P、E 十二组专家聚合实验

从仓库根目录运行。每条命令独立使用，默认串行，每个实验启动独立进程。需要并行时可将 dry run 列出的单组命令交给现有 GPU 队列。

| 目标 | 命令 |
|---|---|
| 列出全部命令 | `python run_sensitivity.py --all --dry-run` |
| 全部 12 组 | `python run_sensitivity.py --all` |
| 优先六组 E2、S4、S1、A1、E1、E3 | `python run_sensitivity.py --priority` |
| 补跑剩余六组 | `python run_sensitivity.py S2 S3 A2 P1 P2 P3` |
| 仅 E2 | `python run_sensitivity.py E2` |
| 独立短跑 | `python run_sensitivity.py S4 E2 --T 2 --seed 77` |

启动器默认使用统一 YAML，显式传入 200 个客户端、每轮 20 个、T=500、seed=77、专家步长 0.1、共享步长 1.0、样本数权重、关闭旧诊断。结果位于 `outputs/sensitivity_s77_T500/<ID>/`。可传 `--output-dir`。重复运行会产生带版本号的新目录。已有 G、R 组保持原入口。

## 实验定义

每轮从该实验自身的模型、上传和历史计算同状态下的原始 ExpertCRAFT 候选 C。F 为同状态下按 G1 规则计算的功能候选。各 FC 层分别处理权重和偏置拼接后的向量。历史使用实际采用的未乘服务器步长的更新。未干预的专家层始终使用 C。共享参数沿用 base.py 的样本加权 FedAvg。

| ID | 干预范围 | 计算规则 |
|---|---|---|
| S1 | FC2 | 0.67 C |
| S2 | FC2 | 0.50 C |
| S3 | FC2 | 0.80 C |
| S4 | FC2 | C × ‖F‖₂ / ‖C‖₂，保留原方向并匹配 G1 候选范数 |
| A1 | FC2 | C × ‖C‖₂ / ‖C‖M，校准整个更新 |
| A2 | FC1、FC2 | 分组执行 A1 |
| P1 | FC2 | G1 对角度量取 0.5 次幂后匹配原迹 |
| P2 | FC2 | 同上，取 1.25 次幂 |
| P3 | FC2 | 同上，取 1.5 次幂 |
| E1 | FC1 | 使用下文可分离度量执行功能投影 |
| E2 | FC1、FC2 | FC1 使用 E1，FC2 使用 G1 |
| E3 | FC1、FC2 | 每组使用 R3 度量平滑和历史等距映射 |

先比较 H0、G2、S4、G1 的方向与幅度，再用 S1～S3 判断是否需要动态校准。比较 H0、E1、G1、E2 判断 FC1 的额外影响。每组沿自身轨迹计算控制量，跨实验的候选范数无需逐轮相等。

## 度量实现

令 a 为实际选中专家的未二次归一化路由概率，x 为专家输入，s 为 FC1 预激活，z = GELU(s)。客户端正常训练时，在所有路由 Token 上累计统计，不修改梯度、损失或路由，也不访问未参与客户端。服务端逐专家先求和后归一化，不对统计重复乘样本权重。

- FC2 沿用 G1 的加权二阶和 ∑ a² [z,1]²。末位对应偏置。
- FC1 分别估计 X = ∑ a² x² / ∑ a² 和 B = ∑ a² GELU′(s)² / ∑ a²。以本轮开始时全局 FC2 每列平方范数乘 B 得到行因子 H。权重使用 H 与 X 的外积，偏置使用 H。这里近似分离了输入特征与局部激活导数，也未建模 FC1、FC2 之间的交叉项。该对角度量无需 Fisher 或完整 Jacobian。
- 各组原始对角向量除以均值再加 0.1，得到 D。A 组再将均值校准为 1。P 组逐元素求 D 的指定次幂并重新缩放，保持与 G1 相同的迹。FC2 的对角向量扩展到每个输出，偏置维度与原实现一致。
- 功能投影将客户端更新和历史按度量平方根逐坐标缩放，在变换空间调用原始求解器，再除以同一平方根。E3 逐组在对数域保留 0.9 的历史度量，插值后匹配当轮迹。历史使用上一轮度量的平方根变换。首次激活和旁路后重置，详见 [R3 说明](README_riemannian.md)。
- 模拟器通过上传状态的附加属性传递统计。默认 12 个专家下，每客户端每轮 S1～S3 无额外统计，S4、A1、P 组约 48 KiB，E1 约 60 KiB，A2、E2、E3 约 108 KiB，均按 FP32 计算。

## 核查

`python tests/test_expert_sensitivity.py` 运行 CPU 测试。完整训练时，results.csv 共 501 条，sensitivity.csv 每轮 24 条，共 12024 条，包括未干预的组。

- status 取 ok、unchanged、bypass 或明确的退化原因。有效上传少于两个时遵循原始零更新或单客户端旁路，包括 S 组。退化时回退 C。
- baseline_norm、norm 为原始与实际候选范数，norm_ratio 为二者之比（实际除以原始），cosine 表示方向相似度。零向量无方向，留空。
- S4 的 norm 应接近 functional_norm。A1、A2 的 response_after 应接近 baseline_norm。response_before 和 response_after 是同一度量下的局部功能范数代理，不代表真实分类损失。
- E3 的 transport_cosine 记录历史等距映射前后的方向余弦。未计算的指标留空。对比不同方法时核对分区、客户端序列和第 451～500 轮平均准确率。
