# Absolute Return Market-Residual V1 — V1/V2 March-April Comparison

最终 replay outcome：`TWO_LAYER_REPLAY_FAIL`。

## March → April 核心结果

| H | V1 March daily Rank IC | V1 April daily Rank IC | V2 March daily Excess Rank IC | V2 April daily Excess Rank IC | V1 April D10-D1 | V2 April Excess D10-D1 | V2 April Market Pearson |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 0.097149 | -0.031788 | 0.032531 | 0.006366 | -0.00137682 | -0.00122716 | -0.077006 |
| 240 | 0.104671 | -0.005653 | 0.048855 | -0.020048 | -0.00178346 | -0.00633006 | 0.141705 |
| 480 | 0.090128 | -0.040058 | 0.053365 | -0.050357 | -0.00699344 | -0.01763333 | 0.200984 |

## 五个研究问题

1. **V1 信息中有多少属于 market/common component？** 本实验不能从 V1 单一 raw head 唯一识别一个因果百分比；可识别的证据是 V2 April Market Head 在核心 horizon 的独立 timestamp-level 表现。三个 Pearson 依次为 -0.077006, 0.141705, 0.200984。
2. **March 是否仍有 stock-level alpha？** 核心 horizon 同时满足 daily excess Rank IC>0 且 D10-D1>0 的数量为 3/3。
3. **Excess alpha 是否泛化到 April？** 核心 horizon 同时满足两项正向条件的数量为 0/3；预注册终局为 `TWO_LAYER_REPLAY_FAIL`。
4. **positive pooled + negative cross-section 是否由混合导致？** Market Head 在 April 未形成三个核心 horizon 一致的正证据，因此不能用 common component 解释 V1 的 pooled/cross-sectional 分歧。
5. **March 正 → April 负是否减少？** V1 核心 daily Rank IC 翻负 3/3，V2 excess 翻负 2/3。

横截面减去同一 market return 不改变真实标签排序；改善或退化来自 V2 学到的 score，而非指标换名。
April 冻结 V1 合法 Label 人口仅覆盖每日 24 个上午采样时刻；V1/V2 使用完全相同人口，结论不能外推到下午。
V1 critical artifact SHA 全部复核不变；May 未读取，June 未读取。
