# Courage Strict V2 Alpha Score Exposure Forensic Report

## 1. Executive conclusion

Primary diagnosis: `MULTIFACTOR_INSTABILITY`.

该结论是冻结预测与 signal-time observable 的关联性取证，不是因果归因，也不改变正式 `TWO_LAYER_REPLAY_FAIL`。

直接回答根因问题：模型在 March 和 April 并非押了完全不同的一类股票；高分端持续偏向低波动、低 MA20 bias、较小市值和较低换手。但 April 同时出现暴露强度/局部方向变化与多个因子 future payoff 翻转，因此不是单一机制。

## 2. Data/provenance

- Frozen checkpoint SHA-256: `fbcfef0286a7bceeadd1af8994a7cc85dfea49f0fa1b4ffab3a45eb43a28fed7` (epoch 1).
- March: 1,226,880 prediction rows / 1,008 timestamps.
- April: 1,187,328 prediction rows / 1,008 timestamps.
- Core score is inverse-scaled `alpha_prediction_h`; D10 is always the highest score.
- May and June were not read. All calendars and predictions are fail-closed before 2026-05-01.
- April conclusions only apply to the frozen morning replay target population; they do not extrapolate to afternoon signals.

## 3. What does the model score?

The strongest observable score associations are listed below (top rows across 120/240/480m):

480m 的代表证据：slow_daily_vol_20 score exposure 为 -0.1662→-0.6307，future payoff 为 -0.1144→+0.0347；slow_daily_ma20_bias exposure 为 -0.4396→-0.3658，payoff 为 -0.0611→+0.4399。与此同时 rolling beta exposure 局部换向。

|   horizon | feature                          |   score_exposure_march |   score_exposure_april |   score_delta |
|----------:|:---------------------------------|-----------------------:|-----------------------:|--------------:|
|       480 | slow_daily_vol_20                |                -0.1662 |                -0.6307 |       -0.4645 |
|       240 | slow_daily_vol_20                |                -0.1377 |                -0.6099 |       -0.4722 |
|       120 | slow_daily_vol_20                |                -0.1703 |                -0.5960 |       -0.4257 |
|       480 | slow_daily_ma20_bias             |                -0.4396 |                -0.3658 |        0.0738 |
|       120 | stock_high_low_range_20__mean_60 |                -0.3026 |                -0.4224 |       -0.1197 |
|       120 | stock_realized_vol_60            |                -0.3242 |                -0.4110 |       -0.0868 |
|       120 | stock_realized_vol_20__mean_60   |                -0.3498 |                -0.4091 |       -0.0593 |
|       240 | slow_daily_ma20_bias             |                -0.4068 |                -0.3429 |        0.0639 |
|       120 | slow_daily_ma20_bias             |                -0.4061 |                -0.3045 |        0.1016 |
|       120 | stock_realized_vol_240           |                -0.3575 |                -0.4060 |       -0.0484 |
|       480 | stock_realized_vol_240           |                -0.3530 |                -0.4030 |       -0.0500 |
|       240 | stock_high_low_range_20__mean_60 |                -0.2644 |                -0.4028 |       -0.1384 |
|       240 | stock_realized_vol_240           |                -0.3343 |                -0.4025 |       -0.0682 |
|       240 | stock_realized_vol_60            |                -0.3117 |                -0.3982 |       -0.0865 |
|       480 | stock_realized_vol_60            |                -0.3201 |                -0.3926 |       -0.0725 |
|       240 | stock_realized_vol_20__mean_60   |                -0.3212 |                -0.3922 |       -0.0710 |
|       120 | stock_realized_vol_20__mean_30   |                -0.3192 |                -0.3900 |       -0.0708 |
|       120 | stock_realized_vol_20__mean_15   |                -0.3049 |                -0.3831 |       -0.0782 |
|       480 | stock_high_low_range_20__mean_60 |                -0.2766 |                -0.3829 |       -0.1063 |
|       480 | stock_realized_vol_20__mean_60   |                -0.3355 |                -0.3825 |       -0.0471 |

## 4. Stable vs shifted exposures

在 240/480m 的 79 个 material feature-horizon 行中，29 行为稳定暴露加 payoff 翻转，25 行为暴露符号/幅度变化。相关摘要会重复计数，数量不等于独立因子数。

|   horizon | feature                                |   score_exposure_march |   score_exposure_april | candidate_explanation    |
|----------:|:---------------------------------------|-----------------------:|-----------------------:|:-------------------------|
|       240 | slow_daily_vol_20                      |                -0.1377 |                -0.6099 | EXPOSURE_MAGNITUDE_SHIFT |
|       480 | slow_daily_vol_20                      |                -0.1662 |                -0.6307 | EXPOSURE_MAGNITUDE_SHIFT |
|       120 | slow_daily_vol_20                      |                -0.1703 |                -0.5960 | EXPOSURE_MAGNITUDE_SHIFT |
|       120 | sector_positive_breadth_1__mean_60     |                 0.1465 |                -0.0921 | EXPOSURE_SIGN_SHIFT      |
|       240 | sector_positive_breadth_1__mean_60     |                 0.1644 |                -0.0707 | EXPOSURE_SIGN_SHIFT      |
|       120 | sector_amount_ratio_20_median__mean_60 |                 0.1066 |                -0.1015 | EXPOSURE_SIGN_SHIFT      |
|       240 | sector_amount_ratio_20_median__mean_60 |                 0.1182 |                -0.0880 | EXPOSURE_SIGN_SHIFT      |
|       480 | sector_positive_breadth_1__mean_60     |                 0.1678 |                -0.0319 | EXPOSURE_SIGN_SHIFT      |
|       480 | slow_daily_ret_5                       |                -0.3216 |                -0.1289 | EXPOSURE_MAGNITUDE_SHIFT |
|       120 | slow_daily_ret_5                       |                -0.2813 |                -0.0891 | EXPOSURE_MAGNITUDE_SHIFT |
|       240 | slow_turnover_mean_60                  |                -0.0526 |                -0.2447 | EXPOSURE_MAGNITUDE_SHIFT |
|       480 | slow_turnover_mean_60                  |                -0.0649 |                -0.2511 | EXPOSURE_MAGNITUDE_SHIFT |
|       240 | slow_market_cap_log                    |                -0.0276 |                -0.2099 | EXPOSURE_MAGNITUDE_SHIFT |
|       480 | sector_amount_ratio_20_median__mean_60 |                 0.1229 |                -0.0579 | EXPOSURE_SIGN_SHIFT      |
|       120 | rolling_beta_market_240                |                 0.0633 |                -0.1174 | EXPOSURE_SIGN_SHIFT      |

## 5. Factor payoff reversal

|   horizon | feature                             |   future_payoff_march |   future_payoff_april | payoff_sign_flip   |
|----------:|:------------------------------------|----------------------:|----------------------:|:-------------------|
|       480 | slow_daily_ret_5                    |               -0.0469 |                0.5847 | True               |
|       480 | past_stock_return_1200              |               -0.0367 |                0.5053 | True               |
|       480 | past_stock_minus_market_return_1200 |               -0.0374 |                0.4671 | True               |
|       480 | slow_daily_ma20_bias                |               -0.0611 |                0.4399 | True               |
|       480 | past_stock_minus_sector_return_1200 |               -0.0329 |                0.4000 | True               |
|       240 | slow_daily_ret_5                    |               -0.0469 |                0.3862 | True               |
|       240 | past_stock_return_1200              |               -0.0276 |                0.3563 | True               |
|       240 | past_stock_minus_market_return_1200 |               -0.0290 |                0.3253 | True               |
|       240 | slow_daily_ma20_bias                |               -0.0658 |                0.2844 | True               |
|       240 | past_stock_minus_sector_return_1200 |               -0.0296 |                0.2842 | True               |
|       120 | past_stock_return_1200              |               -0.0252 |                0.1983 | True               |
|       120 | past_stock_minus_market_return_1200 |               -0.0280 |                0.1919 | True               |
|       120 | past_stock_minus_sector_return_1200 |               -0.0267 |                0.1730 | True               |
|       120 | slow_daily_ret_5                    |               -0.0404 |                0.1338 | True               |
|       480 | slow_market_cap_log                 |               -0.1249 |                0.0840 | True               |
|       480 | slow_daily_vol_20                   |               -0.1144 |                0.0347 | True               |
|       480 | stock_high_low_range_20__mean_60    |               -0.0857 |                0.1066 | True               |
|       240 | slow_daily_vol_20                   |               -0.1057 |                0.0024 | True               |
|       240 | slow_market_cap_log                 |               -0.0988 |                0.0468 | True               |
|       480 | sector_positive_breadth_1__mean_60  |               -0.0768 |                0.0912 | True               |

## 6. Momentum deep dive

|   horizon | feature                             |   score_exposure_march |   score_exposure_april |   future_payoff_march |   future_payoff_april |
|----------:|:------------------------------------|-----------------------:|-----------------------:|----------------------:|----------------------:|
|       120 | past_stock_minus_market_return_120  |                -0.0992 |                -0.1326 |               -0.0168 |               -0.0256 |
|       120 | past_stock_minus_market_return_1200 |                -0.2315 |                -0.0948 |               -0.0280 |                0.1919 |
|       120 | past_stock_minus_market_return_15   |                -0.0509 |                -0.0671 |               -0.0144 |               -0.0029 |
|       120 | past_stock_minus_market_return_240  |                -0.1112 |                -0.1485 |               -0.0160 |               -0.0331 |
|       120 | past_stock_minus_market_return_30   |                -0.0779 |                -0.0926 |               -0.0237 |               -0.0050 |
|       120 | past_stock_minus_market_return_480  |                -0.1335 |                -0.1278 |               -0.0219 |               -0.0302 |
|       120 | past_stock_minus_market_return_5    |                -0.0325 |                -0.0493 |               -0.0125 |               -0.0011 |
|       120 | past_stock_minus_market_return_60   |                -0.0881 |                -0.1268 |               -0.0274 |               -0.0136 |
|       240 | past_stock_minus_market_return_120  |                -0.0871 |                -0.1238 |                0.0095 |               -0.0273 |
|       240 | past_stock_minus_market_return_1200 |                -0.2414 |                -0.1177 |               -0.0290 |                0.3253 |
|       240 | past_stock_minus_market_return_15   |                -0.0419 |                -0.0483 |                0.0039 |               -0.0064 |
|       240 | past_stock_minus_market_return_240  |                -0.1025 |                -0.1462 |                0.0001 |               -0.0326 |
|       240 | past_stock_minus_market_return_30   |                -0.0632 |                -0.0758 |                0.0062 |               -0.0076 |
|       240 | past_stock_minus_market_return_480  |                -0.1330 |                -0.1352 |               -0.0145 |                0.0122 |
|       240 | past_stock_minus_market_return_5    |                -0.0219 |                -0.0308 |               -0.0001 |               -0.0036 |
|       240 | past_stock_minus_market_return_60   |                -0.0775 |                -0.1112 |                0.0078 |               -0.0163 |
|       480 | past_stock_minus_market_return_120  |                -0.0731 |                -0.1060 |                0.0058 |                0.0211 |
|       480 | past_stock_minus_market_return_1200 |                -0.2670 |                -0.1270 |               -0.0374 |                0.4671 |
|       480 | past_stock_minus_market_return_15   |                -0.0242 |                -0.0266 |                0.0115 |                0.0004 |
|       480 | past_stock_minus_market_return_240  |                -0.0945 |                -0.1296 |               -0.0147 |                0.0173 |
|       480 | past_stock_minus_market_return_30   |                -0.0437 |                -0.0548 |                0.0115 |                0.0031 |
|       480 | past_stock_minus_market_return_480  |                -0.1384 |                -0.1269 |               -0.0058 |                0.0427 |
|       480 | past_stock_minus_market_return_5    |                -0.0083 |                -0.0157 |                0.0045 |               -0.0007 |
|       480 | past_stock_minus_market_return_60   |                -0.0603 |                -0.0901 |                0.0113 |                0.0142 |

`momentum_double_sort.csv` reports future excess in each past-240m-momentum × alpha-score quintile. It diagnoses whether the score adds ordering inside momentum buckets; it is not a new selection experiment.

## 7. Sector-neutral analysis

| period   |   horizon |   raw_rank_ic |   sector_neutral_rank_ic |   raw_spread |   sector_neutral_spread |   known_industry_rows |
|:---------|----------:|--------------:|-------------------------:|-------------:|------------------------:|----------------------:|
| march    |       120 |      0.032531 |                 0.062478 |     0.002902 |                0.003608 |               1127436 |
| march    |       240 |      0.048855 |                 0.079982 |     0.004284 |                0.005931 |               1146598 |
| march    |       480 |      0.053365 |                 0.084448 |     0.005075 |                0.007951 |               1088157 |
| april    |       120 |      0.006366 |                -0.032816 |    -0.001227 |               -0.002267 |                545282 |
| april    |       240 |     -0.020048 |                -0.064357 |    -0.006330 |               -0.007909 |                568380 |
| april    |       480 |     -0.050357 |                -0.121470 |    -0.017633 |               -0.020822 |                567429 |

If April sector-neutral Rank IC remains negative, the reversal is not dominated by between-sector rotation. Unknown industries are excluded only from this diagnostic, not from the official replay.

## 8. Tail robustness

| period   |   horizon |   rank_ic |   original_spread |   trim_0p001 |   winsor_0p001 |   trim_0p005 |   winsor_0p005 |   trim_0p01 |   winsor_0p01 |
|:---------|----------:|----------:|------------------:|-------------:|---------------:|-------------:|---------------:|------------:|--------------:|
| march    |       120 |  0.032531 |          0.002902 |     0.002583 |       0.002855 |     0.002200 |       0.002773 |    0.001718 |      0.002636 |
| march    |       240 |  0.048855 |          0.004284 |     0.003933 |       0.004244 |     0.003369 |       0.004120 |    0.002664 |      0.003935 |
| march    |       480 |  0.053365 |          0.005075 |     0.004799 |       0.005015 |     0.003915 |       0.004985 |    0.002690 |      0.004779 |
| april    |       120 |  0.006366 |         -0.001227 |    -0.001065 |      -0.001218 |    -0.000837 |      -0.001146 |   -0.000755 |     -0.001067 |
| april    |       240 | -0.020048 |         -0.006330 |    -0.005849 |      -0.006342 |    -0.005025 |      -0.006116 |   -0.004303 |     -0.005879 |
| april    |       480 | -0.050357 |         -0.017633 |    -0.016476 |      -0.017616 |    -0.014569 |      -0.017178 |   -0.012345 |     -0.016547 |

Trimming/winsorizing is diagnostic only. The official untrimmed spread and Rank IC remain unchanged.
April 480m D1 分布在 972 只股票和 137 个行业；1% trim 后 spread 仍为 -0.012345，winsorized 后为 -0.016547，因此 extreme winners 不是主要解释。

## 9. Horizon dependence

All seven horizons are retained in the CSV outputs. The 120/240/480m rows are primary; shorter horizons show whether exposure/payoff changes grow with horizon.
April 240m 日 Rank IC 前/后半月为 -0.050805/+0.013786；480m 为 -0.078004/-0.019945。480m 反转更持续，240m 在后半月部分修复。

## 10. Root-cause classification

The selected classification is `MULTIFACTOR_INSTABILITY` under the explicit machine rule in `score_exposure_summary.json`.

## 11. Evidence against alternative explanations

- Sector-only explanation: recovery flag = `False`.
- Extreme-tail-only explanation: 1% trim recovery flag = `False`; April rank evidence remains part of the classification.
- Pure representation shift: material shifted rows = 25, versus stable-exposure/payoff-flip rows = 29.
- Market subtraction cannot mechanically change within-timestamp stock ranks because the same benchmark is subtracted from every stock.
- April sector-neutral 240/480m Rank IC 为 -0.064357/-0.121470，未恢复；行业轮动不是主因。

## 12. Recommended V3 research direction

No V3 was implemented. Based on the diagnosis, the next research-only direction is:

- test factor-neutral targets/rank objectives and robustness conditioning before adding complexity.

## Machine-readable outputs

All core values are in the adjacent JSON/CSV files; figures are explanatory copies only.
