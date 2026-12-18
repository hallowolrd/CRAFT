# 冲突感知共识投影实验

针对 hallowolrd/CRAFT 的 clean_top2_diagnostics 分支 d779fad。把压缩包内容放在仓库根目录，沿用原训练环境。依赖原有 algorithms/base.py、algorithms/expert_craft.py、run_reliable.py 和 cfgs/cifar10_switch_vit_official.yaml。无需运行可靠性实验。没有改动已有文件。请在根目录执行。

```bash
python algorithms/probe_angles.py
python algorithms/test_conflict.py
python run_conflict.py --seed 77 --T 9 --modes original
python run_conflict.py --seed 77 --T 500 --tau 0.01
```

前两条不需要 CIFAR-10。第三条在真实数据上做 10 次聚合，仅检查机制。第四条顺序跑五组。原代码包含第 0 轮，T=500 为 501 次聚合。用 --out 指定新的父目录，已有同名组会报错。若中断可用 --modes 选择剩余组，并指定同一 --out。比较已有结果时先核对 config_used.yaml，确保各组训练设置和 tau 一致。Bash 示例

```bash
python run_conflict.py --T 500 --compare outputs/conflict_s77_T500_tau0.01/{original,soft,fixed,adaptive_ref,full}
```

比较脚本检查初始化和数据划分摘要、24 组记录、轮号和每轮参与者顺序。差值以第一个目录为基准。复核时固定参数，对种子 78、79 等重复全部组，报告各种子的末 50 轮均值差及跨种子均值和标准差。不要把同一条轨迹的 50 轮当作 50 次独立实验。历史 56.87 需要原始配置、results.csv 及指标定义才能直接对比。

## 实验设置

200 抽 20，Top-2，Dirichlet 0.1，sample_count，专家步长 0.1，共享 FedAvg 步长 1。每个专家的 fc1、fc2 各算一次。p 和 rho 都是非零客户端更新对应的归一化样本权重。零行全无或只剩一行时沿用父类。h 是上一轮该组更新的单位方向，首轮为零。a 是样本加权原始更新，若其范数不超过加权范数和的百万分之一则用 h 替代单位共识。保留求解产生的范数，不对参考向量或解额外归一化。

- original 调父类 pinv。另在同样的上传和历史上计算 full，仅记录，不写回模型。
- soft 仅历史参考，mu=10，等价于 lambda=0.1 的等权软约束。
- fixed 共识与历史各半，mu=10。
- adaptive_ref 用 alpha=C/(C+tau) 作为历史系数，mu=10。
- full 同上并取 mu=1+18*alpha。alpha=0.5 时与固定强度对齐。tau=0.01 和强度范围均是起步假设。

conflict.csv 的 C 为按 p_i p_j 加权的负余弦幅值，neg_fraction 是加权负余弦比例，A 为抵消程度，仅诊断。gate 为候选门值，alpha 为实际历史系数。norm 为步长前范数，cos_avg 为解与当前共识的余弦，residual 为投影残差二范数。original 中 full_cos_same 和 full_norm_same 是同输入的模拟结果。空值表示不适用。脚本按各自 C 中位数分组，跨方法的分组成员可能不同。用 original 的同输入差值判断偏转改善，不能据此推断精度。

若 gate 几乎恒定，先检查各层和 fc1/fc2 的 C 分布。可只用原版早期更新统计的正 C 中位数设置 tau，然后在正式实验中冻结。如果大量 C=0，调 tau 不能区分这些组。若只有 soft 优于原版，证据支持正则化。若 adaptive_ref 优于 fixed 且 full 优于 adaptive_ref，才分别支持自适应参考和自适应强度相对这些对照的增益。若 norm 改变明显，还需额外做匹配范数对照才能把收益归因于方向。不要根据官方测试集峰值选参。
