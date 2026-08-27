# Cross-Sectional Alpha V5：120m Outcome / Population Audit

## 结论

机器状态：`PASS_V5_NO_TRAINING_OUTCOME_POPULATION_AUDIT_PRICE_RETURN_CONTRACT_READY`。

本审计从 signal-time PIT 人口出发，不再用未来 `label_valid` 删除股票。结果只覆盖 `[2025-07-01, 2026-04-01)`，没有训练、checkpoint 选择或 April 数据读取。

`expanded_observed_price` 仅把 entry/target 涨跌停锁死且两端 VWAP1 可观测的行补回；它仍是研究价格结果，不是可成交收益。企业行动 crossing 与真正缺失/停牌都没有被填值。
`raw_price_outcome_observed` 只表示原始两端 VWAP 可重算；正式 `price_outcome_observed` 还要求 period mature、无企业行动、无停牌/缺失，且状态为 NORMAL 或 entry/target limit-locked。

## 原始数据来源闭包

- canonical bounded：2,148 只，10,209,696 个 PIT 样本；
- governed relocation fallback：14 只，60,288 个 PIT 样本；
- fallback 清单：001390.SZ, 603211.SH, 603213.SH, 603214.SH, 603215.SH, 603216.SH, 603217.SH, 603219.SH, 603220.SH, 603221.SH, 603222.SH, 603226.SH, 603227.SH, 603406.SH。
- 两类源均逐文件校验 manifest SHA/bytes，并在 parquet scan 层严格 predicate 到 `<2026-04-01`；这不是静默混源。

## 人口与状态

| period   | status                    |    rows |   population_rate |   price_observed_rows |   up_rate_observed |
|:---------|:--------------------------|--------:|------------------:|----------------------:|-------------------:|
| train    | NORMAL                    | 6666739 |        0.91303779 |               6666739 |         0.46837172 |
| train    | ENTRY_LIMIT_LOCKED        |  134153 |        0.01837281 |                134153 |         0.36217602 |
| train    | TARGET_LIMIT_LOCKED       |   73370 |        0.01004833 |                 73370 |         0.89674254 |
| train    | ENTRY_MISSING_OR_INVALID  |  232467 |        0.03183733 |                     0 |       nan          |
| train    | TARGET_MISSING_OR_INVALID |  160999 |        0.02204949 |                     0 |       nan          |
| train    | CORPORATE_ACTION_CROSSING |    8424 |        0.00115370 |                     0 |       nan          |
| train    | SEGMENT_CUTOFF            |   25560 |        0.00350055 |                     0 |       nan          |
| january  | NORMAL                    |  914119 |        0.88400621 |                914119 |         0.49948530 |
| january  | ENTRY_LIMIT_LOCKED        |   28127 |        0.02720044 |                 28127 |         0.35108614 |
| january  | TARGET_LIMIT_LOCKED       |   15009 |        0.01451458 |                 15009 |         0.81331201 |
| january  | ENTRY_MISSING_OR_INVALID  |   29090 |        0.02813172 |                     0 |       nan          |
| january  | TARGET_MISSING_OR_INVALID |   20431 |        0.01975796 |                     0 |       nan          |
| january  | CORPORATE_ACTION_CROSSING |     528 |        0.00051061 |                     0 |       nan          |
| january  | SEGMENT_CUTOFF            |   26760 |        0.02587848 |                     0 |       nan          |
| february | NORMAL                    |  644789 |        0.91158416 |                644789 |         0.48050758 |
| february | ENTRY_LIMIT_LOCKED        |   17716 |        0.02504637 |                 17716 |         0.34381350 |
| february | TARGET_LIMIT_LOCKED       |    8468 |        0.01197182 |                  8468 |         0.88438829 |
| february | ENTRY_MISSING_OR_INVALID  |   20977 |        0.02965668 |                     0 |       nan          |
| february | TARGET_MISSING_OR_INVALID |   15138 |        0.02140167 |                     0 |       nan          |
| february | CORPORATE_ACTION_CROSSING |     240 |        0.00033931 |                     0 |       nan          |
| march    | NORMAL                    | 1131334 |        0.92212278 |               1131334 |         0.43138719 |
| march    | ENTRY_LIMIT_LOCKED        |   21934 |        0.01787787 |                 21934 |         0.35825659 |
| march    | TARGET_LIMIT_LOCKED       |   12300 |        0.01002543 |                 12300 |         0.86268293 |
| march    | ENTRY_MISSING_OR_INVALID  |   35099 |        0.02860834 |                     0 |       nan          |
| march    | TARGET_MISSING_OR_INVALID |   26141 |        0.02130689 |                     0 |       nan          |
| march    | CORPORATE_ACTION_CROSSING |      72 |        0.00005869 |                     0 |       nan          |

## Survivor 中位数与扩展价格人口中位数

| period   |   signal_times |   signal_population_rows |   survivor_rows |   expanded_rows |   recovered_locked_price_rows |   signals_with_center_comparison |   signals_center_changed |   center_changed_rate |   median_center_delta |   median_abs_center_delta |   p95_abs_center_delta |   max_abs_center_delta |   survivor_minimum_pool_fail_signals |   expanded_minimum_pool_fail_signals |
|:---------|---------------:|-------------------------:|----------------:|----------------:|------------------------------:|---------------------------------:|-------------------------:|----------------------:|----------------------:|--------------------------:|-----------------------:|-----------------------:|-------------------------------------:|-------------------------------------:|
| train    |           6024 |                  7276152 |         6666739 |         6874262 |                        207523 |                             5899 |                     5806 |            0.98423462 |            0.00012217 |                0.00013214 |             0.00041933 |             0.00096886 |                                  125 |                                  125 |
| january  |            936 |                  1007304 |          914119 |          957255 |                         43136 |                              917 |                      910 |            0.99236641 |            0.00019859 |                0.00025456 |             0.00067272 |             0.00153176 |                                   19 |                                   19 |
| february |            624 |                   707328 |          644789 |          670973 |                         26184 |                              611 |                      607 |            0.99345336 |            0.00015905 |                0.00016646 |             0.00055917 |             0.00101389 |                                   13 |                                   13 |
| march    |           1008 |                  1226880 |         1131334 |         1165568 |                         34234 |                              987 |                      972 |            0.98480243 |            0.00013606 |                0.00014348 |             0.00042858 |             0.00099610 |                                   21 |                                   21 |

## 涨跌停价格结果相对 survivor 中位数的位置

| period   | execution_state     |   rows |   mean_price_return |   median_price_return |   mean_return_minus_survivor_median |   median_return_minus_survivor_median |   above_survivor_median_rate |   expanded_top10_rate |   expanded_bottom10_rate |
|:---------|:--------------------|-------:|--------------------:|----------------------:|------------------------------------:|--------------------------------------:|-----------------------------:|----------------------:|-------------------------:|
| train    | ENTRY_LIMIT_LOCKED  | 134153 |          0.00744441 |            0.00000000 |                          0.00884251 |                            0.00130774 |                   0.54936528 |            0.25833936 |               0.22459431 |
| train    | TARGET_LIMIT_LOCKED |  73370 |          0.06687804 |            0.08981393 |                          0.06749661 |                            0.08888325 |                   0.90025896 |            0.84147472 |               0.06964699 |
| january  | ENTRY_LIMIT_LOCKED  |  28127 |          0.00624425 |            0.00000000 |                          0.00703373 |                            0.00066057 |                   0.52415828 |            0.22761048 |               0.20869627 |
| january  | TARGET_LIMIT_LOCKED |  15009 |          0.04894407 |            0.06842099 |                          0.04941079 |                            0.06805905 |                   0.81657672 |            0.72716370 |               0.13738424 |
| february | ENTRY_LIMIT_LOCKED  |  17716 |          0.00535858 |            0.00000000 |                          0.00522996 |                            0.00154710 |                   0.58732219 |            0.23306615 |               0.20941522 |
| february | TARGET_LIMIT_LOCKED |   8468 |          0.06040458 |            0.08321545 |                          0.05917934 |                            0.08045033 |                   0.89407180 |            0.82711384 |               0.07156353 |
| march    | ENTRY_LIMIT_LOCKED  |  21934 |          0.00555721 |            0.00000000 |                          0.00826355 |                            0.00178517 |                   0.54367648 |            0.27642017 |               0.20206073 |
| march    | TARGET_LIMIT_LOCKED |  12300 |          0.05901070 |            0.08014561 |                          0.06170348 |                            0.07993920 |                   0.88552846 |            0.81325203 |               0.08008130 |

## 科学解释边界

- V1–V4 的指标仍准确描述未来 Label 有效的 survivor population。
- 本审计判断 survivor conditioning 对总体人口和截面中心的影响，但不把锁死 bar 解释为可成交。
- `CORPORATE_ACTION_CROSSING` 即使存在原始价格，也因未做复权而不进入 expanded center。
- 本次已冻结 price-return alpha-existence 合同；locked VWAP 可观测结果可进入研究目标，但不代表可成交。
- 冻结 V4 checkpoint 不能直接给被旧 Dataset 删除的行出分；完整人口 score-decile 审计需要一个只推理、不过滤未来 outcome 的新 loader，应在 outcome 合同冻结后单独执行。

## 输出

- `population_status_by_period.csv`：四段人口状态总表；
- `population_status_by_date.csv`：逐日状态；
- `population_status_by_minute.csv`：分钟位置状态；
- `population_status_by_industry.csv`：PIT 行业状态；
- `population_status_by_turnover.csv`：60日 PIT 换手率分档；
- `old_label_vs_v5_outcome_diagnostic.csv`：旧 Label 与重算状态/收益差异（仅诊断，不作硬门）；
- `signal_pool_center_comparison.csv`：逐 signal survivor/expanded center；
- `signal_industry_center_comparison.parquet`：逐 signal×PIT industry center；
- `population_outcomes_120m.parquet`：可复用的逐样本全人口、独立状态 flags、VWAP、offset 与 center；
- `pool_center_summary.csv`：center 漂移摘要；
- `locked_price_outcome_position.csv`：锁死价格结果的方向与 tail 位置；
- `manifest.json`：输入、代码、输出哈希和边界。
