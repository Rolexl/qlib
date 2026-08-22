# Absolute Return Continuous V1 `[10%,15%]` PIT 训练报告

## 结论

8卡 BF16 训练和完整一月 Valid 评测均已完成。50-step 验证把最佳 checkpoint 定位在 step 650；step 650 后 Valid loss 整体恶化，说明细粒度验证是必要的。

但在完全相同的 `[10%,15%]` Valid 行上，新缩池模型没有战胜旧 `[5%,15%]` 训练模型：标准化 Huber、RMSE skill、ACC、BAcc、AUC和Pearson均略差，仅 Rank IC 与 Top−Bottom 略好。因此当前 Development 证据不支持直接把 `[10%,15%]` 升级为唯一正式训练池；它更适合保留为条件池候选，等待新的独立时间块确认。

## 训练身份

- 框架：`absolute_return_continuous_v1`；共享 PatchTST、7个收益头。
- 唯一输入变化：PIT池由 `[5%,15%]` 缩至严格 T-1 `[10%,15%]`。
- Train：`[2025-07-01, 2026-01-05)`，1,627,920条。
- Valid：`[2026-01-05, 2026-02-02)`，236,736条。
- 8卡、每卡batch 128、全局batch 1024、BF16、1 epoch，共1,590 steps。
- 每50 steps完整验证，共32个验证点；best step 650。
- 正式训练耗时约200.7秒；best checkpoint SHA-256：`4154d4be4c04208eaddbfad776a2c23bfa40490ecfbbbb6be1e91e1695e714d8`。
- 先前250-step运行在step 250后中止并标记为不可选择。
- Train/Valid loss图：[TRAIN_VALID_LOSS_CURVE.png](TRAIN_VALID_LOSS_CURVE.png)。

## 新模型完整 Valid 指标

| 指标 | 结果 |
|:--|--:|
| Zero RMSE skill | -0.223% |
| ACC | 52.129% |
| Majority ACC | 51.240% |
| BAcc | 50.975% |
| MCC | +0.03214 |
| AUC | 52.955% |
| Pearson | +0.01827 |
| Rank IC | +0.06696 |
| Top−Bottom | +0.001317 |

## 同人口旧模型对照

| 指标 | 旧 `[5,15]` 模型 | 新 `[10,15]` 模型 | 新−旧 |
|:--|--:|--:|--:|
| Standardized Huber | 0.645193188 | 0.645630535 | +0.000437347 |
| Zero RMSE skill | -0.170% | -0.223% | -0.053个百分点 |
| ACC | 52.486% | 52.129% | -0.357个百分点 |
| BAcc | 51.437% | 50.975% | -0.462个百分点 |
| AUC | 53.049% | 52.955% | -0.093个百分点 |
| Rank IC | +0.06591 | +0.06696 | +0.00105 |
| Top−Bottom | +0.001142 | +0.001317 | +0.000176 |

## 边界

一至三月数据已用于选池，因此本结果是 Development 证据，不是独立 Test。未读取2026-04-01及以后数据；未执行refit、策略、回测、交易或远端推送。

## 训练后数据语义补充

2026-08-21 多源审计确认原始 OHLCV 抽样无错，但发现 V1 将 `R=复牌` 当成停牌，并且分钟序列没有包含 09:30 开盘集合竞价。V2 parity 进一步确认：状态修复不会恢复当前 Label，集合竞价合并也不改变任何 Label offset，但会改变 60 只分层股票中 0.3593% 的有效 stock-feature cells。

因此本报告中的 V1 checkpoint 和指标继续作为历史结果保留，不做原地修订；任何 V2 对照必须重建 Feature/sequence 后重新训练。详见 [SOURCE_SEMANTICS_V2_DECISION_AND_PARITY_20260821.md](SOURCE_SEMANTICS_V2_DECISION_AND_PARITY_20260821.md)。
