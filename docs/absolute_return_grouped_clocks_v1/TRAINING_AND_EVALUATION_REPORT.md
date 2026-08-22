# Absolute Return Direct V1：短/中/长分组时钟训练与评测报告

## 1. 结论

最终决策：`FAIL_GROUPED_CLOCKS_DEVELOPMENT_STABILITY_GATE`。

本实验严格保留 V1 的数据、12 个分钟特征、5 个 T-1 慢特征、行业 embedding、1200 分钟 lookback、共享 PatchTST 和七个绝对收益头。没有使用 Market＋Residual 分解。唯一模型变化是增加短/中/长三个轻量 residual adapter，并让三个 group 独立选择训练时钟。

训练时钟确实存在差异，但不是此前失败的主要原因：三个 group 最终都在 joint warm-up 后选择最早的 step 250。模型在 March 有正 RMSE skill 和正排序证据，到了 April 再次整体反转，尤其 240/480 分钟最严重。

- March：RMSE `0.01949232`，zero-RMSE skill `+0.231%`，ACC `50.25%`，balanced ACC `51.16%`，Rank IC `+0.07170`。
- April：RMSE `0.01702839`，zero-RMSE skill `-1.148%`，ACC `47.96%`，balanced ACC `46.70%`，Rank IC `-0.12805`。
- April 120/240/480 分钟 Rank IC 分别为 `-0.09523/-0.27035/-0.36767`，Top−Bottom spread 也全部为负。
- 因此不能晋升模型。此后经用户单独授权，冻结 checkpoint 又执行了一次 May post-terminal Test；May 仍未恢复能力。June/July/August 未读，未执行 refit、策略、回测或交易。

## 2. 实验设计

### 2.1 单一模型结构

```text
V1 dynamic/slow/industry input
          ↓
shared V1 PatchTST encoder
          ↓
  short adapter → 5/15/30/60 heads
  mid adapter   → 120 head
  long adapter  → 240/480 heads
          ↓
七个直接绝对收益预测
```

共同成分与个股 residual 没有拆分；最终输出也不是多个独立模型的平均。先 joint warm-up 1000 steps，再冻结共享 encoder。三个 adapter/head group 在同一批次上并行训练，但 optimizer state 和候选时钟相互独立；最后把选中的三个 group state 精确组装进 March-origin 的同一共享 checkpoint。

### 2.2 时间划分

| Origin | Train（左闭右开） | Valid（左闭右开） | Train rows | Valid rows |
|---|---|---|---:|---:|
| 2026-01 | 2025-07-01—2026-01-05 | 2026-01-05—2026-02-02 | 7,301,712 | 1,034,064 |
| 2026-02 | 2025-07-01—2026-02-02 | 2026-02-02—2026-03-02 | 8,335,776 | 707,328 |
| 2026-03 | 2025-07-01—2026-03-02 | 2026-03-02—2026-04-01 | 9,043,104 | 1,226,880 |

每个 origin 都重新拟合严格 train-only scaler、从相同 seed 和架构重新训练。三个 origin 在选择时等权，避免 January/March 较大的样本数主导结果。April `[2026-04-01, 2026-05-01)` 只在时钟冻结和 checkpoint 组装后读取一次。

### 2.3 固定训练参数

- 8×GPU DDP、BF16；每卡 batch 256，global batch 2048；每卡 8 workers。
- AdamW，learning rate `3e-4`，weight decay `1e-2`，gradient clip `1.0`。
- joint warm-up：1000 steps。
- short candidates：`250/500/1000/1500/2000/3000`。
- mid candidates：`250/500/750/1000/1500/2000`。
- long candidates：`250/500/750/1000/1500`。
- 选择指标：三个 rolling origins 的 group equal-head raw RMSE 平均；相对差异不超过 `0.1%` 时取更早 step。

真实 8 卡 BF16 smoke PASS：每卡 peak reserved 约 `4.80 GiB`，联合和冻结 encoder 后的 grouped step 均完成。

## 3. 滚动时钟结果

下表是三个 origins 等权后的 group raw RMSE。`—` 表示该 step 不属于该 group 的预注册候选。

| Group step | Short 5–60 | Mid 120 | Long 240–480 |
|---:|---:|---:|---:|
| 250 | 0.00895967 | 0.01996256 | 0.03446871 |
| 500 | 0.00895867 | 0.01995883 | 0.03451795 |
| 750 | — | 0.01995159 | 0.03454117 |
| 1000 | 0.00896139 | 0.01996349 | 0.03449296 |
| 1500 | 0.00895747 | 0.01994690 | 0.03444682 |
| 2000 | 0.00896104 | 0.01996738 | — |
| 3000 | 0.00896035 | — | — |

数值最低点分别是 short 1500、mid 1500、long 1500，但相对 step 250 的改善都小于预注册的 `0.1%` 平局带，且不同月份并不一致。因此三个 group 均选择 step 250。这一规则避免根据 March 的局部下降事后延长训练。

组装 checkpoint：

- path：`artifacts/absolute_return_grouped_clocks_v1/run_v1/assembled_model.pt`
- SHA-256：`4b7c88ed6820e67f8aad3ba998905d6d7a426a239fc82a62eaf64dcdd182a8d9`

## 4. March 与 April 完整评测

### 4.1 March（参与时钟选择，不是 Test）

| H | Rows | RMSE | Zero skill | Bias | Pearson | Rank IC | Spread | ACC | BAcc | MCC | AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1,139,144 | 0.00404225 | -0.024% | -0.00006978 | -0.00758 | +0.03004 | -0.000088 | 54.28% | 50.00% | +0.00000 | 49.77% |
| 15 | 1,137,601 | 0.00760580 | +0.036% | +0.00014221 | +0.00904 | +0.03914 | +0.000170 | 52.65% | 50.07% | +0.00159 | 50.30% |
| 30 | 1,135,749 | 0.01095316 | +0.057% | +0.00052361 | +0.02565 | +0.04889 | +0.000781 | 49.32% | 50.59% | +0.01190 | 50.84% |
| 60 | 1,132,483 | 0.01539870 | +0.134% | +0.00117126 | +0.04895 | +0.06646 | +0.002222 | 49.08% | 51.13% | +0.02373 | 52.15% |
| 120 | 1,131,334 | 0.02184513 | +0.339% | +0.00256222 | +0.08511 | +0.08696 | +0.004442 | 49.60% | 51.70% | +0.03535 | 53.67% |
| 240 | 1,146,598 | 0.03125598 | +0.636% | +0.00531799 | +0.12337 | +0.11120 | +0.008580 | 49.01% | 52.39% | +0.05026 | 56.08% |
| 480 | 1,088,157 | 0.04534521 | +0.440% | +0.00914354 | +0.11472 | +0.11919 | +0.012240 | 47.78% | 52.28% | +0.05037 | 57.54% |

March 越长 horizon 的排序诊断越好，但 point forecast 的总体 RMSE 改善很小，5 分钟甚至不如零预测。

### 4.2 April Development replay

| H | Rows | RMSE | Zero skill | Bias | Pearson | Rank IC | Spread | ACC | BAcc | MCC | AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 578,012 | 0.00447343 | -0.172% | -0.00021518 | -0.03159 | -0.00740 | -0.000670 | 53.83% | 50.00% | +0.00000 | 50.05% |
| 15 | 576,857 | 0.00712698 | -0.176% | -0.00013364 | -0.05944 | -0.02728 | -0.001764 | 55.18% | 50.30% | +0.01432 | 49.23% |
| 30 | 575,379 | 0.00924396 | -0.301% | +0.00013031 | -0.08577 | -0.04978 | -0.003067 | 48.55% | 48.38% | -0.03211 | 47.61% |
| 60 | 572,942 | 0.01182066 | -0.582% | +0.00011333 | -0.10492 | -0.07865 | -0.004811 | 48.24% | 48.27% | -0.03438 | 47.47% |
| 120 | 547,960 | 0.01470645 | -0.965% | -0.00010860 | -0.11479 | -0.09523 | -0.006850 | 49.23% | 48.87% | -0.02260 | 48.04% |
| 240 | 570,162 | 0.02882867 | -2.147% | -0.00078527 | -0.29346 | -0.27035 | -0.029638 | 41.79% | 42.03% | -0.16098 | 38.64% |
| 480 | 569,238 | 0.04299858 | -3.695% | -0.00234803 | -0.41465 | -0.36767 | -0.059495 | 38.89% | 39.02% | -0.22798 | 33.23% |

April 5/15 分钟的裸 ACC 看起来不低，但 balanced ACC 约 50%，主要来自类别比例；30–480 分钟的 Pearson、Rank IC、spread、MCC 与 AUC 同时转负，不能解释成单纯阈值偏差。

### 4.3 May post-terminal frozen Test

May 在 April terminal failure 后才由用户另行授权打开。评测固定使用同一个 assembled checkpoint、Train scaler、特征、Label 和指标；没有训练、调参、checkpoint 选择或 scaler fit，因此 May 结果不能挽救或改写 April 的失败结论。

| H | Valid rows | RMSE | Zero skill | Pearson | Rank IC | Spread | ACC | BAcc | MCC | AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 437,377 | 0.00528622 | -0.009% | -0.01456 | +0.02037 | -0.000181 | 54.74% | 50.00% | +0.00000 | 49.12% |
| 15 | 436,346 | 0.00850642 | -0.001% | -0.01982 | +0.02300 | -0.000368 | 53.82% | 48.66% | -0.05179 | 48.22% |
| 30 | 435,058 | 0.01095246 | -0.060% | -0.01518 | +0.01204 | -0.000708 | 48.54% | 48.37% | -0.03241 | 47.65% |
| 60 | 432,980 | 0.01379088 | -0.077% | -0.00688 | +0.01985 | -0.000481 | 48.77% | 48.82% | -0.02329 | 48.32% |
| 120 | 412,343 | 0.01809666 | -0.089% | -0.00019 | +0.03098 | -0.000119 | 49.37% | 49.04% | -0.01912 | 49.28% |
| 240 | 405,637 | 0.03360342 | -0.266% | -0.02847 | -0.00570 | -0.002145 | 45.95% | 46.79% | -0.06333 | 45.90% |
| 480 | 380,326 | 0.04891842 | -0.404% | -0.03369 | -0.02013 | -0.007238 | 43.19% | 45.20% | -0.09396 | 43.22% |

May 7-head 等权汇总：RMSE `0.01987921`、zero skill `-0.129%`、ACC `49.20%`、balanced ACC `48.13%`、MCC `-0.04056`、AUC `47.39%`、Pearson `-0.01697`、Rank IC `+0.01149`、spread `-0.001606`。短周期普通 ACC 的 53%–55% 仍主要来自类别比例；长周期与整体 point/direction 指标均未通过。

## 5. 与现有冻结实验的关系

| Model | March RMSE | March zero skill | April RMSE | April zero skill | April ACC | April BAcc |
|---|---:|---:|---:|---:|---:|---:|
| V1 step 2000 | **0.01936603** | **+0.546%** | 0.01703457 | 约 -1.2% | **53.25%** | **52.03%** |
| V2 multi-rate Market＋Residual | 0.019474 | +0.472% | **0.016973** | -1.718% | 50.31% | 47.94% |
| 本实验 V1 grouped clocks | 0.01949232 | +0.231% | 0.01702839 | **-1.148%** | 47.96% | 46.70% |

本实验没有超过 V1 step 2000 的 March point forecast，也没有改善 April 方向稳定性。April RMSE 比旧 V1 仅约好 `0.036%`，远小于稳健晋升所需证据，同时排序与方向指标显著恶化。它也没有超过 V2 multi-rate 的 April RMSE。

因此可以较有把握地排除：

1. **主要问题不是七个 horizon 共用同一停止时钟。** 分组后仍跨月翻转。
2. **主要问题也不只来自 Market loader 的 1210 次循环或 Market＋Residual 分解。** 本实验完全移除该分解后仍失败。
3. **继续调 epoch、容量、dropout 或常规正则的优先级很低。** March 的正信号在 April 变成系统性反向，属于 estimand/状态稳定性问题。

## 6. 下一步建议

建议停止对 grouped-clock 模型继续调参，不晋升 checkpoint。下一项只做一个新的有界 Development 研究：

- 保持 V1 的最终绝对收益输出与共享 backbone；
- 不再增加同源 rolling Feature；
- 将 factor-neutral target/robustness conditioning 作为诊断与训练约束，明确控制低波动、MA20 bias、市值、换手率等跨期暴露；
- 使用相邻开发时间块的 Rank IC/spread 不翻号作为必要稳定性门，同时保留 raw RMSE 门；
- 若控制后仍翻转，停止在现有 OHLCV 信息集上调模型，转向新的状态变量或更直接的数据源。

这不是授权下一轮训练。May 已被一次性消费；June/July/August、refit、策略、回测和交易仍保持禁止。

## 7. 证据定位

- 机器配置：`examples/absolute_return_grouped_clocks_v1/config.json`
- 模型：`qlib/contrib/model/patchtst_absolute_return_grouped_clocks_v1.py`
- 训练与选择：`qlib/contrib/model/absolute_return_grouped_clocks_v1.py`
- 执行入口：`examples/absolute_return_grouped_clocks_v1/run.py`
- 训练终态：`artifacts/absolute_return_grouped_clocks_v1/run_v1/_training_manifest.json`
- 评测终态：`artifacts/absolute_return_grouped_clocks_v1/run_v1/_terminal_manifest.json`
- March/April 完整机器指标：`artifacts/absolute_return_grouped_clocks_v1/run_v1/evaluation/{march,april}/metrics.json`
- March/April 行级预测：`artifacts/absolute_return_grouped_clocks_v1/run_v1/evaluation/{march,april}/predictions.parquet`
- May 报告：`artifacts/absolute_return_grouped_clocks_v1/may_postterminal_evaluation/authorization-824053b3bea48307585648fa/MAY_POSTTERMINAL_REPORT.md`
- May 机器指标与预测：同目录 `metrics.json`、`predictions.parquet`
- May 接受 manifest：同目录 `_may_postterminal_evaluation_v4_manifest.json`
