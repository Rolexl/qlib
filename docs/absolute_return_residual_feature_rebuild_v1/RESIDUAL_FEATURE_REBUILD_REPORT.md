# Absolute Return — Stock Residual Feature Rebuild V1

结论：`FAIL_RESIDUAL_GATE`。最佳 checkpoint：step `1500`。

本实验独立预测：`个股未来绝对收益 − 同时点PIT池未来共同收益`。输入为 12 项个股/行业分钟特征、5 项 T-1 慢变量、有效行业身份，以及 54 项市场条件序列。市场真实未来收益只用于构造监督标签，没有进入输入。

## 完整January评测

|   horizon |   rows |     rmse |   skill_vs_no_info |   skill_vs_ridge |      ACC |     BAcc |       MCC |      AUC |   Pearson |   daily_rank_ic |   positive_day_fraction |   bootstrap_ci_low |   bootstrap_ci_high |
|----------:|-------:|---------:|-------------------:|-----------------:|---------:|---------:|----------:|---------:|----------:|----------------:|------------------------:|-------------------:|--------------------:|
|       240 | 898778 | 0.026692 |          -0.006476 |        -0.002803 | 0.541452 | 0.507946 |  0.021285 | 0.519864 |  0.052512 |        0.078892 |                0.684211 |           -2e-05   |               2e-06 |
|       480 | 845926 | 0.03985  |          -0.008868 |        -0.005108 | 0.554513 | 0.499854 | -0.000501 | 0.511241 |  0.048348 |        0.078046 |                0.722222 |           -5.3e-05 |              -0     |

两个 horizon 的 Pearson 都为正（`0.0525/0.0483`），逐日横截面 Rank IC 都约为 `0.078`；这说明模型确实学到了“同一时点哪些股票相对更强”的排序信息。但是绝对残差 RMSE 仍比 zero baseline 差 `0.648%/0.887%`，BAcc 仅 `50.79%/49.99%`，240m bootstrap 跨零，480m 上界仍略低于零。

这不是“完全没信号”，而是信号主要表现为横截面排序，尚不足以预测残差的绝对幅度与方向。因为市场支路也 FAIL，不能把两者相加冒充通过的绝对收益模型。

## 训练参数

- Train `4,705,824` 条；完整 Valid-select `1,310,112` 条，固定选择样本 `100,000` 条；January Evaluation `1,034,064` 条。
- 240/480m；1200m lookback；stock/market 双 PatchTST encoder 后 late fusion；参数 `754,690`。
- 8 GPU BF16；global batch 512；AdamW lr `3e-4`、weight decay `1e-2`；validation steps `250/500/1000/1500/2000`。
- Loss：equal-head standardized Huber；best step 1500，Valid Huber `0.437847`。
- Baseline：zero、Train mean/median、5m residual momentum/reversal、Train-only 100k terminal Ridge。

Train/Valid综合与逐头loss曲线已保留在本地运行artifact中；按PR体积和数据边界规则不提交artifact目录。

未读取 2026-04-01 及以后数据；未执行绝对收益重组、refit、策略、回测、交易或远端推送。
