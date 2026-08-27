# V8A–V8D 统一 Rank 标准评测

状态：`V8_ABCD_STANDARD_RANK_EVALUATION_COMPLETE_FORMAL_FROZEN_FAIL_UNCHANGED`。

本报告按照仓库级[横截面 Rank 模型统一评测标准](../CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md)，对
V8A–V8D 已冻结 checkpoint 和 January/February/March 预测做事后统一评测。optimizer updates 为 `0`，
未重新选择 checkpoint，最新读取日期为 `2026-03-31`，April 及以后未读取。

## 结论

| 模型 | 宽截面排序 | Top-tail | 收益点预测 | 相对同人口 Rank-Ridge 增量 |
|---|---|---|---|---|
| V8A | `REAL_BUT_WEAK` | `FAIL` | `FAIL` | `FAIL` |
| V8B | `REAL_BUT_WEAK` | `FAIL` | `FAIL` | `FAIL` |
| V8C | `REAL_BUT_WEAK` | `FAIL` | `FAIL` | `FAIL` |
| V8D | `FAIL` | `FAIL` | `FAIL` | `FAIL` |

最精确的解释是：

1. V8A/V8B/V8C 三期平均 Rank IC 都为正，但至少一个迁移期的5日 circular block下界不为正，属于真实但弱、时间不稳定的宽排序信息；V8D在February直接转负。
2. 四组都至少有一个关键迁移期 `Top20−Middle <= 0`。February 四组全部为负，因此 Top-tail 全部FAIL。
3. 四个弱收益头三期RMSE均未超过当期最强预注册基线，输出标准差仅为target的约 `1.6%—12.6%`，收益幅度预测全部FAIL。
4. 四组都没有在Rank IC和Top20两项上跨三期稳定超过同人口Rank-Ridge。排序Loss变化没有形成可确认的非线性模型增量。
5. Rank-Ridge是唯一三期Rank IC和Top20均值都为正的方案，但其January/February Top20 block下界仍不为正；应称为“当前最稳定基线”，不能升级成稳定Top-tail PASS。

## 评测人口

四组与Rank-Ridge逐行使用相同的完整signal-time PIT人口；score percentile和TopK身份先在完整人口上冻结，随后才应用future outcome observability mask。

| 时段 | 交易日 | signals | PIT行数 | outcome coverage | 日间成员retention | 行业HHI |
|---|---:|---:|---:|---:|---:|---:|
| January Select-valid | 20 | 936 | 610,896 | 95.22% | 94.82% | 0.0200 |
| February Development | 14 | 648 | 524,352 | 95.04% | 93.11% | 0.0184 |
| March Development | 22 | 1,032 | 658,152 | 95.04% | 93.26% | 0.0210 |

February只有14个交易日，因此置信区间不应过度解读。本报告使用5交易日circular moving-block bootstrap、5,000次、固定seed `20260827`，避免历史非循环block的边缘权重偏差。

## 宽截面 Rank

`IC lower95`是按有序交易日重采样的单侧95%下界；ICIR没有年化。

| 模型 | 时段 | Rank IC | IC lower95 | ICIR | Rank IC为正日期 |
|---|---|---:|---:|---:|---:|
| Rank-Ridge | January | 0.0628 | 0.0366 | 0.90 | 80.0% |
| V8A | January | 0.0569 | 0.0347 | 0.84 | 75.0% |
| V8B | January | 0.0382 | 0.0161 | 0.66 | 80.0% |
| V8C | January | 0.0394 | 0.0216 | 0.64 | 75.0% |
| V8D | January | 0.0330 | 0.0189 | 0.95 | 85.0% |
| Rank-Ridge | February | 0.0466 | 0.0299 | 1.43 | 92.9% |
| V8A | February | 0.0196 | 0.0063 | 0.65 | 85.7% |
| V8B | February | 0.0320 | 0.0095 | 0.70 | 92.9% |
| V8C | February | 0.0188 | -0.0065 | 0.35 | 78.6% |
| V8D | February | -0.0084 | -0.0167 | -0.36 | 35.7% |
| Rank-Ridge | March | 0.0379 | 0.0147 | 0.56 | 72.7% |
| V8A | March | 0.0130 | -0.0072 | 0.22 | 59.1% |
| V8B | March | 0.0077 | -0.0175 | 0.09 | 45.5% |
| V8C | March | 0.0528 | 0.0269 | 0.76 | 72.7% |
| V8D | March | 0.0142 | -0.0071 | 0.22 | 59.1% |

V8C只在March明确超过Rank-Ridge的Rank IC均值，增量为 `+0.0149`，但配对下界为 `-0.0060`，仍不能确认模型增量。其余候选在所有时期的Rank IC均值都低于Ridge。

## Top-tail

下表spread单位为bp；`Top20 L95`是Top20−Middle单侧95%下界。winner/loser lift必须成对解释。

| 模型 | 时段 | Top10−Middle | Top20−Middle | Top20 L95 | D10−D1 | Top20 winner lift | Top20 loser lift |
|---|---|---:|---:|---:|---:|---:|---:|
| V8A | January | +5.56 | +8.10 | +2.78 | +24.43 | 0.944 | 0.733 |
| V8B | January | +6.68 | +7.76 | +3.07 | +6.77 | 0.852 | 0.675 |
| V8C | January | -4.85 | -0.15 | -10.19 | -7.65 | 0.776 | 0.609 |
| V8D | January | +8.24 | +5.93 | +2.10 | +18.07 | 0.974 | 0.836 |
| V8A | February | -4.35 | -3.77 | -8.71 | -5.22 | 0.753 | 0.690 |
| V8B | February | -8.38 | -6.11 | -14.07 | -2.83 | 0.722 | 0.631 |
| V8C | February | +1.74 | -0.53 | -8.13 | -13.11 | 0.769 | 0.703 |
| V8D | February | +2.13 | -1.20 | -5.79 | -11.48 | 0.930 | 0.969 |
| V8A | March | -5.84 | -3.62 | -10.19 | -8.06 | 0.859 | 0.803 |
| V8B | March | +4.68 | +3.17 | -2.82 | -18.10 | 0.791 | 0.727 |
| V8C | March | -0.97 | +4.87 | -4.12 | +13.10 | 0.742 | 0.582 |
| V8D | March | +5.11 | +5.75 | -1.89 | +14.71 | 0.987 | 0.926 |

February是共同失败点。尤其V8D的Top20 winner lift为 `0.930`、loser lift为 `0.969`，净方向捕获为负，说明Top-sensitive objective没有隔离赢家。March中V8B/V8C/V8D的Top20均值虽为正，但block下界全部小于0，证据不足。

![Decile returns](DECILE_RETURN_CURVES.png)

![Daily metrics](DAILY_RANK_IC_TOP20.png)

## Rank方向指标

这里的ACC是横截面上下半区准确率：`score_pct > 0.5` 对 `target_pct > 0.5`，不是raw score正负。

| 模型 | 时段 | ACC | BAcc | AUC | MCC |
|---|---|---:|---:|---:|---:|
| V8A | January | 51.79% | 51.79% | 52.43% | 0.0360 |
| V8B | January | 51.35% | 51.35% | 51.81% | 0.0270 |
| V8C | January | 51.48% | 51.49% | 51.70% | 0.0297 |
| V8D | January | 51.08% | 51.08% | 51.45% | 0.0216 |
| V8A | February | 50.62% | 50.62% | 50.80% | 0.0125 |
| V8B | February | 50.98% | 50.98% | 51.45% | 0.0196 |
| V8C | February | 50.61% | 50.61% | 50.82% | 0.0122 |
| V8D | February | 49.78% | 49.78% | 49.68% | -0.0044 |
| V8A | March | 50.50% | 50.50% | 50.73% | 0.0100 |
| V8B | March | 50.38% | 50.39% | 50.65% | 0.0077 |
| V8C | March | 52.12% | 52.13% | 52.86% | 0.0426 |
| V8D | March | 50.41% | 50.41% | 50.74% | 0.0082 |

这些结果与Rank IC一致：整体只有很弱的上下半区判别，不能解释为稳定方向预测能力。最好的单点是V8C March，但它没有跨期复现。

## 弱收益头

收益方向AUC使用连续`return_prediction`，ACC/BAcc使用零阈值；不能与上表的横截面Rank方向混为一谈。

| 模型 | 时段 | RMSE skill vs最佳基线 | pred std / target std | 收益ACC | BAcc | AUC | pred上涨率 |
|---|---|---:|---:|---:|---:|---:|---:|
| V8A | January | -0.251% | 1.62% | 50.70% | 50.74% | 52.23% | 93.83% |
| V8B | January | -0.347% | 1.90% | 51.13% | 51.15% | 51.95% | 78.38% |
| V8C | January | -0.741% | 10.01% | 49.60% | 49.60% | 49.53% | 58.04% |
| V8D | January | -0.208% | 4.29% | 50.06% | 50.11% | 49.36% | 96.64% |
| V8A | February | -0.129% | 1.86% | 50.21% | 50.25% | 51.59% | 96.72% |
| V8B | February | -0.209% | 2.34% | 50.59% | 50.63% | 51.85% | 85.92% |
| V8C | February | -0.764% | 12.63% | 50.17% | 50.18% | 50.27% | 67.03% |
| V8D | February | -0.108% | 4.29% | 49.84% | 49.89% | 49.56% | 98.03% |
| V8A | March | -0.072% | 1.66% | 49.95% | 49.98% | 52.30% | 94.74% |
| V8B | March | -0.135% | 1.86% | 50.24% | 50.26% | 51.61% | 82.48% |
| V8C | March | -0.366% | 9.66% | 50.91% | 50.93% | 51.06% | 67.16% |
| V8D | March | -0.024% | 3.89% | 50.03% | 50.07% | 50.41% | 97.59% |

January/February的最佳RMSE基线是Train-only Return-Ridge；March是Train mean。四个收益头均严重压缩，并存在明显prediction intercept偏置。某些AUC略高于50%，但原始数值预测仍没有RMSE增量。

## 相对 Rank-Ridge

- V8A/V8B在January的Top20增量分别为 `+6.03/+5.69bp`，单侧下界为正，但February变成 `-8.03/-10.37bp`，是典型Select-valid选择偏差。
- V8C March的Rank IC增量为 `+0.0149`，但下界 `-0.0060`；Top20增量为 `-0.10bp`。
- V8D March Top20只比Ridge高 `+0.78bp`，下界为 `-7.49bp`，不能视为稳定改善。
- 没有一个模型在January/February/March同时获得正的Rank IC和Top20配对增量。

![Ridge paired deltas](RIDGE_PAIRED_DELTAS.png)

## Score语义与暴露

- V8A/V8B/V8C均持续明显偏向较低T-1换手率、较低波动和较低MA20 bias；其中V8B对换手率的score exposure约为 `-0.68—-0.70`。
- V8D对换手率暴露接近零，但对MA20 bias的暴露与A/B/C方向相反；V8B与V8D的score Rank correlation只有January `0.079`、February `0.045`、March `0.021`。
- 因此A–D不是同一score的小幅Loss校准，而是学到了不同因子混合；换目标并未产生共同稳定的tail机制。

![Model score correlations](MODEL_SCORE_CORRELATION.png)

## Checkpoint与历史边界

V8A–V8D是在当前Stable-Rank selector冻结前完成的历史实验。历史没有保存所有validation step的逐日预测及全部可恢复权重，因此不能事后真实重选checkpoint。本评测保留原best step：V8A `2250`、V8B `1250`、V8C `250`、V8D `250`，不追溯覆盖原正式FAIL。

四组`loss_curve.json`、总/分项Train-Valid曲线、best/latest checkpoint均存在；运行目录与文档图片SHA一致。

## 机器产物

完整产物位于：
[standard_rank_evaluation_v1](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/manifest.json)。

主要文件：

- [evaluation_summary.json](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/evaluation_summary.json)
- [rank_summary_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/rank_summary_metrics.csv)
- [tail_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/tail_metrics.csv)
- [rank_direction_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/rank_direction_metrics.csv)
- [point_and_direction_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/point_and_direction_metrics.csv)
- [comparator_paired_bootstrap.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/comparator_paired_bootstrap.csv)
- [grouped_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/grouped_metrics.csv)
- [score_exposure_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/score_exposure_metrics.csv)

本评测没有授权或执行训练、refit、策略、回测、交易或远端推送。
