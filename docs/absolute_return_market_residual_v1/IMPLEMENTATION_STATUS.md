# Absolute Return Market-Residual V1 — Implementation Status

状态：`D0_D4_COMPLETE`
终局：`TWO_LAYER_REPLAY_FAIL`
终态验证：`PASS_V2_D0_D4_TERMINAL_VERIFICATION`

## 阶段状态

- D0 `PASS`：V1 Label、PIT universe、Market/Excess target、coverage 与 parity 已审计；未训练。
- D1 `PASS`：Market target/context 以独立 timestamp store 物化，未复制进股票 bins。
- D2 `PASS`：8 GPU DDP、BF16；Train `[2025-07-01, 2026-03-02)`，March 仅按复合 standardized Huber 选中 epoch 1。
- D3 `PASS`：March Market / Excess / reconstructed Raw 全量行级预测和 V1/V2 对照已落盘。
- D4 `COMPLETE_FAIL_OUTCOME`：冻结 checkpoint/scaler 的 April replay 完成，无训练、无 scaler fit、无 checkpoint selection。

## 核心结论

March 120/240/480 Excess daily Rank IC 分别为 `0.032531 / 0.048855 / 0.053365`，且 D10-D1 全为正；March 仍存在 stock-level ranking signal。

April 120/240/480 Excess daily Rank IC 为 `0.006366 / -0.020048 / -0.050357`，D10-D1 为 `-0.00122716 / -0.00633006 / -0.01763333`。没有一个核心 horizon 同时满足正 daily Rank IC 与正 spread，因此预注册结果为 FAIL。

April Market Pearson 为 `-0.077006 / 0.141705 / 0.200984`。240/480m 的 common component 有正预测证据，但 Stock Excess 的横截面翻转仍存在；两层拆分没有解决 March→April 稳定性问题。

## 终态完整性

- March：`1,008` 个独立 Market timestamps，`1,226,880` 条股票预测。
- April：`1,008` 个独立 Market timestamps，`1,187,328` 条股票预测。
- prediction reconstruction 最大误差：`1.7347e-18`；target reconstruction：`0`。
- 同 timestamp Market prediction 唯一且与股票行完全一致；V1 critical hashes 未改变。
- April 冻结 V1 合法 Label 仅覆盖每日 24 个上午采样时刻，结论不能外推到下午。
- May 未读取；June 未读取。

两次被终态 verifier 拦截的非 canonical Market 推理证据已完整保存在 `artifacts/absolute_return_market_residual_v1/superseded_*`，未冒充正式结果。

## 正式文档

- `TARGET_AND_MARKET_CONTRACT.md`
- `TRAINING_REPORT.md`
- `MARCH_VALID_REPORT.md`
- `APRIL_REPLAY_REPORT.md`
- `V1_V2_COMPARISON.md`
