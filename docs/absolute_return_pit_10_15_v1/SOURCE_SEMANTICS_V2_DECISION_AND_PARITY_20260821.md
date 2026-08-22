# Source Semantics V2 决策与 Parity（2026-08-21）

## 决策

接受并冻结以下 V2 数据语义：

```text
停复牌：N=False / S=True / R=False / R&S=fail-closed
集合竞价：有效 09:30 成交合并进第一根 09:31 bar
历史 V1 artifact：保持不变
Label：保持 V1 身份，不重建
Feature/sequence：V2 训练前必须按新口径重建
```

机器结论：

```text
PASS_V2_PARITY_FEATURE_REBUILD_REQUIRED_LABEL_REBUILD_NOT_REQUIRED
```

实现：[source_semantics_v2.py](../../qlib/contrib/data/absolute_return_direct_v1/source_semantics_v2.py)

执行脚本：[remediate_source_semantics_v2.py](../../examples/absolute_return_continuous_v1/remediate_source_semantics_v2.py)

Manifest：[_source_semantics_v2_manifest.json](../../artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/_source_semantics_v2_manifest.json)

## 停复牌修复

V2 在 `[2025-04-01, 2026-04-01)` 修正了 559 个 `R` 行：

```text
V1: R -> is_suspended=True
V2: R -> is_suspended=False
```

`N/S/R&S` 没有发生非预期变化。修正后的版本化表为：

[effective_dated_status_v2_preapril.parquet](../../artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/effective_dated_status_v2_preapril.parquet)

历史 V1 表未修改。

### 对当前 Label 的影响

已有 Label 中有 1,612 行的 target 日期落在这些复牌日，其中 568 行属于当前 10%—15% PIT 条件。但这些行当前全部已经因为其他独立原因无效：

| Horizon | `ENTRY_MISSING_OR_INVALID` | `TARGET_LIMIT_LOCKED` | 当前有效 |
|---:|---:|---:|---:|
| 5 | 10 | 0 | 0 |
| 15 | 30 | 0 | 0 |
| 30 | 60 | 0 | 0 |
| 60 | 120 | 0 | 0 |
| 120 | 240 | 0 | 0 |
| 240 | 480 | 0 | 0 |
| 480 | 249 | 423 | 0 |

没有 `TARGET_MISSING_OR_INVALID` 行可因本次修复恢复，因此 V2 不需要重新物化 Label。结果见 [status_label_impact.csv](../../artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/status_label_impact.csv)。

## 集合竞价 Parity

样本为 60 只 10%—15% PIT 股票，按沪深交易所 × 小/中/大市值六个分层各取 10 只；区间为 182 个交易日，共 10,920 个股票日。

| 项目 | 数量 | 比例 |
|---|---:|---:|
| 有效 09:30 集合竞价 | 10,909 | 99.90% |
| 第一根 open 改变 | 8,038 | 73.61% |
| 第一根 high 改变 | 2,492 | 22.82% |
| 第一根 low 改变 | 2,102 | 19.25% |
| 第一根 close 改变 | 0 | 0% |

V2 合并规则：

```text
open   = 09:30 auction open
high   = max(09:30 high, 09:31 high)
low    = min(09:30 low, 09:31 low)
close  = 09:31 close
vol    = 09:30 vol + 09:31 vol
amount = 09:30 amount + 09:31 amount
```

如果 09:30 为零成交量占位，则只删除占位，不覆盖 09:31。

## Feature 影响

60 只股票共比较 19,126,235 个双方有效的 stock-feature cells，其中 68,719 个改变，占 0.3593%。可用性和缺失 mask 均未改变。

| Feature | 改变 cells | 改变率 | 最大绝对变化 |
|---|---:|---:|---:|
| 成交额相对 20 分钟均值 | 21,740 | 0.9533% | 1.407268 |
| 成交量相对 20 分钟均值 | 21,740 | 0.9533% | 1.407268 |
| 20 分钟 VWAP 偏离 | 21,704 | 0.9459% | 0.029127 |
| 20 分钟高低价区间 | 3,535 | 0.1541% | 0.037115 |
| 1/5/20 分钟收益 | 0 | 0% | 0 |
| 20 分钟实现波动率 | 0 | 0% | 0 |

这说明修复不是全局重写：它只改变依赖量价和高低价的局部特征，价格收益、实现波动率及全部 mask 保持不变。完整结果见 [opening_auction_feature_summary.csv](../../artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/opening_auction_feature_summary.csv)。

## Label 影响

现有 signal grid 的 entry offset 固定落在 `minute_slot = 2 mod 5`；七个 horizon 都是 5 的倍数，而一天是 240 槽，因此 entry 和 target 都不会落到被合并的 `minute_slot=0`。

七个 horizon 的检查结果均为：

```text
entry_on_auction_merged_slot = 0
target_on_auction_merged_slot = 0
label_value_touched = False
```

结果见 [opening_auction_label_offset_parity.csv](../../artifacts/absolute_return_pit_10_15_v1/source_semantics_v2/opening_auction_label_offset_parity.csv)。

## 是否立即重训

当前不直接训练。V2 改变的是 Feature 而非 Label，所以正确的后续顺序是：

1. 建立 V2 feature/sequence provider，引用新状态身份并执行集合竞价合并；
2. 对 V1/V2 做同样本 feature parity 和 scaler 审计；
3. 只训练一组同 seed、同模型、同 batch、同学习率的 10%—15% PIT 对照；
4. 每 50 steps 验证并保存最佳 checkpoint，同时输出 Train/Valid loss 图和完整分钟 horizon 指标；
5. V2 若没有稳定改善，则不继续扩大训练。

训练、测试集扩展、holdout、策略、回测、实盘和远端推送没有由本次数据修复自动授权。
