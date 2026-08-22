# Absolute Return Market-Residual V1 — Target and Market Contract

决策：`PASS_V2_D0_TARGET_AND_MARKET_CONTRACT`。本阶段未训练、未拟合 scaler、未选择 checkpoint。

## V1 Label 审计

- signal：V1 PIT membership、合法 signal grid 与 1-in-5 采样时刻；membership 每日刷新，使用 T-1 已知事实。
- entry：signal 时刻或之后第一个完整 1 分钟 VWAP 窗口。
- exit：entry 之后 H 个官方交易分钟的完整 1 分钟 VWAP 窗口；官方轴跨午休与交易日。
- raw return：`exit_vwap1 / entry_vwap1 - 1`，不含成本，不解释为可成交净收益。
- entry/exit 停牌、锁死、无有效 VWAP、未成熟或跨公司行动时，仅对应 horizon mask=false。
- V2 raw target 直接读取冻结 V1 Label bin；没有重定义成交价格或合法性。

## Market / Excess 合同

- `R_m(t,h)`：同一 signal timestamp、同一 horizon 下，V1 5%–15% PIT pool 中合法 raw target 的等权均值。
- benchmark minimum：至少 30 只，且不少于该时刻合法 signal pool 的 50%。
- `A_i(t,h) = R_i(t,h) - R_m(t,h)`；market target 独立按 timestamp 存储，不复制进每股票 bin。
- 同一 timestamp/horizon 的 market target 唯一；leave-one-out=false。
- 减去同一 market 常数不改变真实横截面排序；V2 验证的是学习稳定性，不是标签 Rank 的机械变化。

## Market input

`market_ret_1_ew / market_ret_5_ew / market_ret_20_ew / market_realized_vol_20_median / market_positive_breadth_1 / market_amount_ratio_20_median`。

所有输入只聚合 feature timestamp 当时 PIT member 且 feature available 的股票；覆盖少于 30 只或 50% 时 fail-closed。

## Train + March 审计

| H | unique benchmark timestamps | alpha rows | max parity error | alpha mean |
|---:|---:|---:|---:|---:|
| 120 | 8,280 | 9,372,458 | 1.49e-08 | 1.31e-14 |
| 15 | 8,280 | 9,470,593 | 7.45e-09 | 4.2e-13 |
| 240 | 8,460 | 9,515,949 | 1.49e-08 | 1.17e-11 |
| 30 | 8,280 | 9,452,969 | 7.45e-09 | -1.77e-12 |
| 480 | 8,366 | 9,370,915 | 2.98e-08 | 4.38e-13 |
| 5 | 8,280 | 9,484,972 | 7.45e-09 | 4.68e-13 |
| 60 | 8,280 | 9,421,997 | 2.98e-08 | 2.58e-12 |

合法 benchmark timestamp 上的 constituent coverage：

| H | min | median | p95 | signal-grid missing rate |
|---:|---:|---:|---:|---:|
| 5 | 920 | 1,135.0 | 1,345.0 | 4.1667% |
| 15 | 916 | 1,134.0 | 1,342.0 | 4.1667% |
| 30 | 918 | 1,133.0 | 1,339.0 | 4.1667% |
| 60 | 915 | 1,129.0 | 1,335.0 | 4.1667% |
| 120 | 900 | 1,123.0 | 1,331.0 | 4.1667% |
| 240 | 896 | 1,117.0 | 1,323.0 | 2.0833% |
| 480 | 880 | 1,112.0 | 1,318.0 | 3.1713% |

## April Development 审计

| H | unique benchmark timestamps | alpha rows | max parity error | alpha mean |
|---:|---:|---:|---:|---:|
| 120 | 483 | 547,007 | 1.49e-08 | 1.15e-11 |
| 15 | 504 | 576,857 | 7.45e-09 | 2.26e-12 |
| 240 | 504 | 570,162 | 2.98e-08 | -2.44e-11 |
| 30 | 504 | 575,379 | 7.45e-09 | -1.93e-12 |
| 480 | 504 | 569,238 | 1.49e-08 | -1.22e-11 |
| 5 | 504 | 578,012 | 3.73e-09 | 2.39e-12 |
| 60 | 504 | 572,942 | 1.49e-08 | 8.08e-12 |

合法 benchmark timestamp 上的 constituent coverage：

| H | min | median | p95 | signal-grid missing rate |
|---:|---:|---:|---:|---:|
| 5 | 1,014 | 1,148.0 | 1,233.0 | 50.0000% |
| 15 | 1,015 | 1,145.5 | 1,230.0 | 50.0000% |
| 30 | 1,013 | 1,143.5 | 1,227.0 | 50.0000% |
| 60 | 1,010 | 1,140.0 | 1,222.0 | 50.0000% |
| 120 | 1,002 | 1,138.0 | 1,218.0 | 52.0833% |
| 240 | 988 | 1,129.5 | 1,224.0 | 50.0000% |
| 480 | 991 | 1,133.5 | 1,224.0 | 50.0000% |

April 冻结 V1 Label mask 只在每日 24 个上午采样时刻提供合法 target；下午采样行仍保留但对应 head mask=false。因此这里的 50% missing 是冻结 V1 评测人口事实，不是 benchmark constituent coverage 失败。V2 不补写下午 Label，D4 继续在与 V1 完全相同的人口上比较；这是 April replay 解释边界。

## 边界与隔离

- Train/March V1 catalog SHA：`f82c5d5a3d6f71ba3ab510d179b685e7952e8dd28397b1f6150ce5bc15a0025a`。
- April V1 catalog SHA：`bf031bfc33d0ad07d95f5f1b4adc078c7bc242ce15e4db6a8b9c1776277a4eb6`。
- V2 overlay provider manifest：`data/absolute_return_market_residual_v1/provider_manifest.json`。
- 所有 source/provider calendar 均严格 `< 2026-05-01`；May 未读取，June 未读取。
- V1 critical artifacts 已记录 SHA 快照；D2/D3/D4 结束后必须逐项复核不变。
