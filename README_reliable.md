# 可靠性感知专家聚合

适配 hallowolrd/CRAFT 的 clean_top2_diagnostics 分支。解压到仓库根目录，保留原有 algorithms/base.py、algorithms/expert_craft.py 和 cfgs/cifar10_switch_vit_official.yaml。使用仓库原训练环境。未包含 CIFAR-10 数据或训练结果。

## 运行

```bash
python algorithms/test_reliable.py
python run_reliable.py --seed 77 --T 500 --lam 0.1
```

第一条使用随机图像和真实模型检查实现。第二条依次跑原版、等权软约束和分层计数软约束。加入 --with-all 可增加所有层统计所有 token 的消融实验。脚本复用同一输出目录下已有 results.csv 的实验，改代码后请换目录或移走旧结果。输出在 outputs/reliable_s77_T500_L0.1 下。单独运行主方法可用

```bash
python algorithms/expert_reliable.py --cfg cfgs/cifar10_switch_vit_official.yaml --m 200 --frac 20 --seed 77 --T 500 --expert_rho_mode sample_count --rel_mode task --rel_lambda 0.1 --run_name reliable_task
```

## 求解

沿用原版非零更新掩码、样本量归一化目标 rho、单位历史 h、24 组、专家步长 0.1 及共享 FedAvg 步长 1。零个可用更新时返回零，一个时沿用原始更新。两个及以上时令 S=diag(sqrt(r))，计算

    d = h + U.T S (S U U.T S + lambda I)^(-1) S (rho - U h)

代码用 torch.linalg.solve 求解至多 20 阶方程。没有另行归一化 d。若全部可靠性为零，软目标的解为 h。原版 pinv 的截断与正则化不同，极小 lambda 不保证逐位复现原版。

uniform 取 r=1。all 对所有层使用原计数。task 在第 2、4 层使用全 token，在第 6 层使用 CLS 的 Top-2 计数。以同一组当轮非零更新客户端的正计数中位数为 tau，取 q=c/(c+tau)，r=q/mean(q)。均值包含零计数。这个饱和函数限制大计数的影响，均值归一化保持组内平均惩罚强度一致。它衡量相对激活量，不能识别所有人都训练不足的情形，也不能证明方向质量。第 6 层的全 token 日志仍沿用原统计。task 通过临时包装 base.collect_layer_token_counts 携带单独的 CLS 统计，适配当前单进程训练流程，勿与 expert_diagnostics 同开。

## 分析

默认脚本验证 0 到 T 的逐轮记录及参与者顺序，输出末轮、末 50 轮均值、峰值和相对原版的末 50 轮均值差。另行比较可运行

```bash
python run_reliable.py --compare outputs/reliable_s77_T500_L0.1/{original,uniform,task}
```

上面的花括号需要 Bash。比较自选目录时还应核对 config_used.yaml 中的数据、模型、种子、学习率和评估设置。原表 56.87 的统计口径尚未确认。以同次复跑原版为对照。task 减 uniform 衡量计数加权的增益，task 减 all 衡量末层 CLS 选择的增益。reliability.csv 中 usable 是非零更新数，r_std 接近零表示可靠性几乎没有区分度，norm 是应用服务器步长前的更新范数。若要调 lambda，可在验证集比较 0.03、0.1、0.3，固定后用多个配对种子报告。不要按官方测试集峰值挑选超参数。

本次仅完成 CPU 合成测试。真实模型、20 个参与客户端、两轮，非专家参数在相同上传下与原版逐项相同。双精度小矩阵直接解对照最大绝对误差约 1.9e-15。未运行完整 CIFAR-10 训练。
