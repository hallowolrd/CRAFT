# ExpertCRAFT 的 Top-2 诊断

基于 clean 的 f013729。沿用原训练环境和数据，不依赖 SciPy。默认关闭。仅适用于官方 CIFAR-10 协议、4 专家、Top-2。仅在模拟环境中使用，诊断程序需要能读取训练图像和客户端标签。没有向训练或聚合提供诊断反馈。

## 运行

在仓库根目录执行。第一条命令使用合成数据，无需下载。第二条命令使用真实训练流程，从第 0 轮跑到第 2 轮。正式实验请沿用原命令的所有设置，仅追加 --expert_diagnostics true 并使用独立的 --run_name。

```bash
python algorithms/check_expert_diagnostics.py
python algorithms/expert_craft.py --cfg cfgs/cifar10_switch_vit_official.yaml --m 100 --frac 10 --T 2 --seed 77 --expert_diagnostics true --run_name top2_smoke
```

参数 --diag_every 10 表示每 10 轮进行一次功能诊断，另外固定包含 0、1、2、5 轮。--diag_images 256 为每组图像数。--diag_min 8 和 --diag_cap 512 限制每种组合的最小可用 Token 数与最大随机采样数。内存不足可调低 cap 或 images，改变诊断采样时需注明。仅诊断会增加时间和内存，原始聚合只运行一次。

## 结果

查看实际运行目录下的 diagnostics。层号和专家号从 1 开始。all 含 CLS，cls 单独统计 CLS。最后一层重点看 cls。无有效分母、零向量或秩相关不可定义时留空。按层、scope、part 分组，跨轮汇总比例时用分子 _num 之和除以分母 _den 之和。后缀 _05 使用 ±0.05 的方向阈值。

- routing_diagnostics.csv 每轮按专家记录。pair_jsd 为六种组合的 JSD，partner_jsd 为给定专家时三个搭档的 JSD，未激活的客户端不参与该专家的条件统计。within 和 half_between 使用首个本地 epoch 的打乱样本按奇偶拆分。比较相近样本量下的客户端内和客户端间差异。分半还包含本地模型随训练变化的影响。每层共享的数值在四个专家行重复。每个功能诊断轮计算更新相关性。partial_corr 对秩做线性残差化，控制标签及单专家分布 JSD。客户端对共享客户端，相关性只作描述性分析。
- functional_diagnostics.csv 比较 FC1、FC2 或完整参数方向与同一完整专家的加权输出变化，FC 行不隔离单层功能。优先看 full。false_conflict 以负参数余弦为条件，hidden_conflict 以正参数余弦为条件。二者均不能直接代表任务损失。
- coactivation_diagnostics.csv 固定轮初输入、Top-2 和原始门控权重。D 为拼接输出的内积，J 为相加输出的内积。compensation 统计 D 为负时 J 变正的比例，cross_conflict 反向。available 和 used 分别为可用和实际使用的 Token 数。compensated 与 unresolved 对应 D<0 下的 J>0 和 J<0，两组分别在三候选共同有效的客户端对上比较平均对齐程度，同一个客户端可重复出现。
- candidate_losses.csv 在另一组不重叠的训练图像上使用各候选完整前向，路由随候选变化。craft 为真实更新，avg 为专家样本量 FedAvg 步长 1，matched 为按每个 FC 参数组匹配实际 CRAFT 更新范数的 FedAvg。三者共享同一份聚合后非专家参数。unmatchable_groups 大于零表示部分组平均更新为零，无法匹配非零目标。损失是轮级指标，不能将其直接归因于某一组合。
- probes.json 保存固定训练索引及采样设置。两组都保留在原训练划分内，仅沿用测试预处理，不使用测试图片。严禁把候选损失当作独立测试准确率。

CPU 回归覆盖 sample_count 与 activation_count，逐轮比较客户端、模型及 CRAFT 历史，结束时比较 Python、NumPy、Torch CPU 随机数状态。GPU 非确定性可能导致跨进程差异。
