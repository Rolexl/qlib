# Absolute Return Market-Residual V1 — Training Report

决策：`PASS_V2_D2_FORMAL_TRAINING`。

- Train：`[2025-07-01, 2026-03-02)`；March Valid：`[2026-03-02, 2026-04-01)`。
- Stock backbone：V1 1200/patch30/stride15/d_model128/3 layers；Market encoder：d_model32/1 layer。
- 参数量：`798,574`；8 GPU DDP、BF16、global batch 2,048。
- loss：`0.5 × standardized Market Huber + 0.5 × standardized Excess Huber`；七 heads 层内等权。
- Market loss 使用独立 timestamp-level loader；每个全局 permutation cycle 内每个 timestamp 恰好一次，循环次数不依赖单个 timestamp 的股票数，因此不会按股票数量重复计权。
- scaler 完成后的正式 epoch/validation 墙钟时间：约 `38.81` 分钟。
- selected epoch：`1`；Valid compound Huber：`0.858838798`。
- Market Huber：`1.157540261`；Excess Huber：`0.560137335`。
- checkpoint SHA-256：`fbcfef0286a7bceeadd1af8994a7cc85dfea49f0fa1b4ffab3a45eb43a28fed7`。
- scaler SHA-256：`312c6c401ac3769c2cca24b38180c028ad8688c363cada4689191c6d2255ee02`；仅由 Train 拟合。
- Qlib Recorder：`79ec2a911b274824aab7a59a87d51f4a`。
- Rank IC/ACC 均未参与 checkpoint selection；May 未读取，June 未读取。

## Loss history

| Epoch | Train Market | Train Excess | Valid Market | Valid Excess | Valid Compound |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.28980503 | 0.49925251 | 1.15754026 | 0.56013733 | 0.85883880 |
| 2 | 0.21472060 | 0.49074143 | 1.20415571 | 0.57399781 | 0.88907676 |
| 3 | 0.18673518 | 0.48236341 | 1.25053655 | 0.59282686 | 0.92168170 |
