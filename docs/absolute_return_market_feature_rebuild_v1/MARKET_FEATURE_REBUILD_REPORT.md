# Absolute Return — Market Feature Rebuild V1

结论：`FAIL_MARKET_FEATURE_REBUILD_GATE`。

这是同一 target、同一时间切分、同一 seed、同一 PatchTST 容量和同一优化器下的配对实验。`control31` 保留原 31 项市场输入；`etf46` 增加 510050/510300/510500 的 15 项简单分钟原语；`enhanced54` 再增加 8 项按有效行业去重后的行业状态中位数/IQR。

## January结果

| variant    |   channels |   horizon |   best_step |   raw_rmse_skill |   raw_pearson |   raw_bacc |   raw_auc |   calibrated_rmse_skill |   probability_bacc |   probability_auc |   bootstrap_ci_low |
|:-----------|-----------:|----------:|------------:|-----------------:|--------------:|-----------:|----------:|------------------------:|-------------------:|------------------:|-------------------:|
| control31  |         31 |       240 |          15 |           0.0008 |        0.1436 |     0.4973 |    0.6224 |                 -0.0277 |             0.5    |            0.6639 |       -2.18345e-05 |
| control31  |         31 |       480 |          15 |           0.0005 |        0.1926 |     0.5    |    0.6393 |                 -0.0474 |             0.4854 |            0.4361 |       -5.58724e-05 |
| etf46      |         46 |       240 |          10 |          -0.0028 |        0.0458 |     0.5349 |    0.571  |                 -0.0282 |             0.4915 |            0.4732 |       -2.22406e-05 |
| etf46      |         46 |       480 |          10 |          -0.0022 |       -0.0215 |     0.5    |    0.4871 |                 -0.0386 |             0.5567 |            0.5621 |       -4.35821e-05 |
| enhanced54 |         54 |       240 |          10 |           0.0025 |        0.1694 |     0.5518 |    0.6362 |                 -0.0277 |             0.51   |            0.5795 |       -2.18345e-05 |
| enhanced54 |         54 |       480 |          10 |          -0.0473 |        0.2168 |     0.5    |    0.6241 |                 -0.0398 |             0.5138 |            0.5177 |       -4.5805e-05  |

增强输入只在 240m raw 层面出现小幅改善：Pearson `0.1694`、BAcc `55.18%`、RMSE skill `+0.246%`。但 480m raw RMSE skill 为 `-4.726%`；December 拟合的校准斜率在两头都退化为 0，calibrated skill 为 `-2.771%/-3.978%`。ETF-only 两头 raw skill 均为负。

因此“市场模型失败”的准确含义仍是：输入里存在局部排序/状态信息，但没有形成跨状态稳定的未来共同收益连续值映射。市场支路不准进入绝对收益重组；个股残差支路可作为独立诊断继续。

## 固定参数

- Train `2025-07-01—2025-11-03`；Valid-select `2025-11-03—2025-12-01`；Calibration `2025-12-01—2026-01-05`；Evaluation `2026-01-05—2026-02-02`。
- 240/480m；1200m lookback；patch 30/stride 15；d_model 32；1 layer；2 heads；FFN 64；dropout 0.1。
- 8 GPU BF16；global batch 512；AdamW lr `3e-4`、weight decay `1e-2`；steps `5/10/15/30/60/120`。
- Loss：equal-head standardized Huber + `0.1 × BCE`；checkpoint 只按固定 Valid-select return Huber。

## 产物

- Machine comparison: `artifacts/absolute_return_market_feature_rebuild_v1/comparison.csv`
- Overlay manifest SHA-256: `a07cd451f4411eb1dbf834f2655bfa42ea874679fd6182338efe6f44cbe9b6a5`
- Contract SHA-256: `e926df2b6a17b003c146c3aee697f45624cd58e20ab48d3aff831a28a14578eb`

未读取 2026-04-01 及以后数据；未执行 refit、策略、回测、交易或远端推送。
