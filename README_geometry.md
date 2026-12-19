# FC2 功能度量实验

在仓库根目录运行。默认依次执行 G1、G3、G4、G5、G6，任一进程退出异常即停止。可指定单组或多组，也可用 dry run 检查启动命令。

```bash
python run_geometry.py --dry-run
python run_geometry.py
```

如需在不同设备独立运行，分别调用单组入口。例如只运行 G3 可使用 `python run_geometry.py G3`。启动脚本不检查显存，不自动跳过已完成实验。框架为重名实验新建带版本后缀的目录。

统一使用 `cfgs/cifar10_switch_vit_unified.yaml`，显式覆盖 m=200、frac=20、T=500、seed=77，专家步长 0.1，共享步长 1.0。FC1 仍用 ExpertCRAFT，每个 FC2 组分别聚合权重与偏置拼接后的向量。服务端记录各方法自身实际采用的更新作为下轮历史。记得沿用 sample_count 并关闭旧版 expert_diagnostics。

## 五种更新

记 U 为有效客户端单位方向组成的矩阵，ρ 为归一化样本权重，h 为单位历史方向，首轮为零。记 P = U†U，c = U†ρ，q = h − Ph。沿用原始求解器的数值伪逆。P 只通过两次矩阵向量乘法应用。

| 编号 | FC2 更新 | 用途 |
|---|---|---|
| G1 | d_F | 在功能度量中求解 CRAFT，再映射回参数空间 |
| G3 | c_F + q | 保留原始历史零空间分量，c_F = P d_F |
| G4 | c_F × ‖c‖ / ‖c_F‖ + q | 仅改变当前分量方向 |
| G5 | c × ‖c‖ / ‖c‖_M + q | 按当前分量功能范数校准幅度 |
| G6 | 0.85 c + q | 仅固定缩小当前分量，无统计上传 |

G1、G3、G4、G5 在每个本地训练批次，按实际 Top-2 路由和未经二次归一化的概率 a 累加 a² [z, 1]²，z 为进入 FC2 的隐藏激活，末位表示偏置。使用所有路由 Token。服务器逐专家汇总参与客户端的和，再除以该向量的均值，记为 m。这样会抵消统一的 Token 数分母，不能再次乘样本数。单进程框架通过客户端 state_dict 附加属性传递这些统计，不增加模型参数。真实联邦部署需要额外传输每客户端每轮 12 × 1025 个 FP32 标量，约 48 KiB。

G1、G3、G4 沿用 D1 的对角度量 m + 0.1，将客户端更新和历史更新乘度量平方根后调用原始求解器，最后除以同一平方根。G5 使用 (m + 0.1) / 1.1。D1 在全局模型的独立校准批次上回放候选，本实验使用参与客户端本地训练过程中的统计。两种数据来源不同，训练不需要访问非参与客户端样本。

## 结果核查

默认目录为 `outputs/geometry_s77_T500/<组号>/`。使用 results.csv 的第 451～500 轮和第 401～500 轮计算 Last50 和 Last100，并检查与 H0 的客户端序列和划分摘要。单种子结果只用来初筛。

geometry.csv 按每个 FC2 组每轮一行记录，默认共 6012 行。范数均未乘服务器步长。空字段表示该组未计算此项。

- status 为 ok 表示正常求解。bypass 表示有效上传不足两个，沿用原始零更新或单客户端规则。no_mass、zero_current、zero_response、zero_cf 表示相应分母退化并回退至原始候选。统计缺失或遇到非有限更新会报错。
- route_mass_sq 表示累计路由概率平方和。current_norm、history_norm、baseline_norm 分别为 ‖c‖、‖q‖、同一模型状态下原始 CRAFT 候选的范数。
- functional_norm 为 ‖d_F‖。cf_over_c 为 ‖c_F‖ / ‖c‖。applied_over_c 为最终更新投影到当前子空间后的范数与 ‖c‖ 之比。G4 应接近 1，G6 应接近 0.85。
- norm 为最终范数。projection_drift 记录相对原始候选的客户端投影变化，允许非零。history_drift 记录 ‖d − Pd − q‖，G3～G6 应接近零，具体误差取决于数值精度。

CPU 自检可运行 `python tests/test_expert_geometry.py`，无需下载 CIFAR-10。
