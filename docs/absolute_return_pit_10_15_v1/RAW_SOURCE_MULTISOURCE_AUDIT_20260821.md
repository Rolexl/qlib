# 原始行情多源交叉审计（2026-08-21）

## 结论

目前没有证据支持“原始 OHLCV 行情普遍错误”。在本次有界样本中，本地分钟线聚合出的未复权日 OHLCV 与腾讯、新浪全部一致，贵州茅台的人工抽查也与 Yahoo Finance 一致；本地快照与 Xianyu 上游原文件逐行一致。

但发现两个数据管线问题：

1. **确定错误：复牌 `R` 被错误标记为停牌。** 代码把所有 `suspend_type != N` 都设为 `is_suspended=True`，但 `R` 的语义是复牌。2025-07-01—2026-03-31 共影响 331 个状态行、284 只股票。
2. **待冻结口径：09:30 开盘集合竞价被模型的 240 槽分钟轴丢弃。** 原文件每天 241 条，其中 09:30 是集合竞价成交，模型只映射 09:31—11:30、13:01—15:00。它不是源数据损坏，但会损失约 1% 日成交量，并改变 79% 样本日的首个开盘价。

综合判断：

```text
PASS_RAW_OHLCV_NO_MISMATCH_IN_SAMPLE /
FAIL_STATUS_SEMANTICS_R_AS_SUSPENDED /
OPEN_AUCTION_POLICY_REVIEW /
RAW_PRICE_DATA_NOT_PRIMARY_FAILURE_CAUSE
```

后续修复与 parity 已完成，见 [SOURCE_SEMANTICS_V2_DECISION_AND_PARITY_20260821.md](SOURCE_SEMANTICS_V2_DECISION_AND_PARITY_20260821.md)。

因此，近期模型效果差不能主要归因于价格、成交量或公司行为原始值错误；应先版本化修正停复牌语义并冻结集合竞价处理，再决定是否重训。

## 审计范围

- 数值读取区间：`[2025-07-01, 2026-04-01)`；没有训练模型。
- 股票：12 只沪深主板股票。
  - 6 只是 2026-01-05 时点 10%—15% PIT 池按交易所 × 市值三分位选出的确定性代表：`600302.SH`、`603618.SH`、`603026.SH`、`002667.SZ`、`002829.SZ`、`002364.SZ`。
  - 6 只是流动性及公司行为锚点：`000001.SZ`、`000333.SZ`、`002594.SZ`、`600000.SH`、`600519.SH`、`601318.SH`。
- 来源：
  - Xianyu 上游原文件；
  - Courage 本地分钟快照及规范化日表；
  - 腾讯未复权日线；
  - 新浪未复权日线；
  - Yahoo Finance 人工独立抽查；
  - 上交所交易规则、历史数据接口和公司行为公告；
  - 巨潮资讯公司行为来源。

审计脚本：[audit_raw_source_multisource.py](../../examples/absolute_return_continuous_v1/audit_raw_source_multisource.py)

机器结果：[audit_summary.json](../../artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1/audit_summary.json)

## 结果明细

### 1. 上游文件与项目快照

12 只股票、每只 43,862 条区间分钟记录，在以下字段上逐行完全相等：

`ts_code/open/high/low/close/vol/amount/trade_date/trade_time`

结果见 [snapshot_upstream_exact_comparison.csv](../../artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1/snapshot_upstream_exact_comparison.csv)。这排除了“从 Xianyu 原文件截取到项目快照时发生数值变换或错位”。

### 2. 外部日 OHLCV

| 项目 | 结果 |
|---|---:|
| 本地 × 外部重叠比较行 | 4,348 |
| OHLCV 全部匹配 | 4,348（100%） |
| 价格不匹配 | 0 |
| 成交量不匹配 | 0 |
| 外部有、本地无的日期 | 0 |
| 本地有、外部无的记录 | 20 |

4,348 行来自 2,174 个股票日分别与腾讯、新浪比较。腾讯成交量以“手”展示，因此允许不超过 100 股的显示取整差；新浪成交量以“股”展示，最大差异只有 1 股。

20 条本地独有记录实际是 10 个停牌股票日 × 两个外部源：本地保存了全日零成交量占位条，腾讯和新浪省略停牌日。它们不是虚假的成交记录，当前标签代码也会因零成交量将其判为不可用。

逐股票结果见 [external_symbol_summary.csv](../../artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1/external_symbol_summary.csv)，逐日结果见 [external_ohlcv_comparison.csv](../../artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1/external_ohlcv_comparison.csv)。

第三源人工抽查：贵州茅台 `2025-07-01` 本地为开 `1409.00`、高 `1411.94`、低 `1403.31`、收 `1405.10`、成交量 `1,987,819` 股，与 Yahoo Finance 完全一致。

### 3. 日线、换手率和市值内部闭合

2,174 个有效股票日全部通过内部闭合：

| 字段 | 最大绝对差 |
|---|---:|
| 分钟收盘价 vs 日收盘价 | 0 |
| 分钟成交股数/100 vs 日成交手数 | 0.01 手 |
| `volume_lots / float_share_10k` vs 换手率 | 0.000050 个百分点 |
| `volume_lots / free_share_10k` vs 自由流通换手率 | 0.000050 个百分点 |
| `close × total_share` vs 总市值 | 0.000050 万元 |
| `close × float_share` vs 流通市值 | 0.000050 万元 |

差异均是存储小数位取整。结果见 [internal_daily_closure.csv](../../artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1/internal_daily_closure.csv)。

### 4. 公司行为

样本区间内本地有 6 个公司行为，腾讯独立返回 6 个，日期与方案全部对应：

- 平安银行：2025-10-15，10 派 2.36 元；
- 美的集团：2025-11-18，10 派 5 元；
- 比亚迪：2025-07-29，10 派 39.74 元、送 8 股、转增 12 股；
- 浦发银行：2025-07-16，10 派 4.1 元；
- 贵州茅台：2025-12-19，10 派 239.57 元；
- 中国平安：2025-10-24，10 派 9.5 元。

本地为 `6/6`、外部为 `6/6`，没有单边遗漏。结果见 [corporate_action_comparison.csv](../../artifacts/absolute_return_continuous_v1/raw_source_multisource_audit_v1/corporate_action_comparison.csv)。上交所也独立确认贵州茅台在 2025-12-19 除权除息。

## 发现的问题

### P0：复牌状态被当成停牌

当前实现：

```python
frame["is_suspended"] = ~frame["suspend_type"].eq("N")
```

位置：`minute_absolute_return_c2_status_r2_v1.py:308`。

外部字段语义为 `S=停牌`、`R=复牌`，因此不能使用“非 N 即停牌”。本区间统计：

| `source_suspend_type` | 行数 | 当前标记为停牌 |
|---|---:|---:|
| N | 938,285 | 0 |
| R | 331 | 331（错误） |
| S | 16 | 16 |
| R&S | 2 | 2（需要日内时段规则） |

当前 5%—15% 和 10%—15% PIT `member_day_attributes` 与这 331 个 `R` 当日没有直接交集，所以该问题不太可能解释最近一次 10%—15% 训练的整体弱表现；但它是必须修复的数据语义错误，不能继续带入新数据版本。

建议新版本映射：

```text
N -> 非停牌
S -> 停牌
R -> 非停牌（复牌）
R&S -> 依据 suspend_timing 构造日内可交易 mask；缺时段则 fail-closed
```

不要原地修改已经接受的历史 artifact；应生成新的状态版本、差异清单和下游影响清单。

### P1：开盘集合竞价未进入分钟序列

源文件每天严格 241 条：

```text
09:30 集合竞价 1 条
09:31—11:30 120 条
13:01—15:00 120 条
```

官方轴是 240 个窗口，标签/特征代码只按 `minute_window_end` 匹配。因此 09:30 行找不到槽位并被丢弃。

12 只样本的影响：

- 集合竞价成交量占全天均值约 1.00%；各股票均值范围 0.39%—1.47%；
- 各股票日内占比的 95 分位范围 0.91%—4.98%；
- 排除集合竞价后，2,184 个股票日中 1,724 日（78.94%）的首个开盘价变化；
- 日最高价变化 6.18%，日最低价变化 6.91%，收盘价不变。

这不是原始行情错误，而是尚未明确冻结的建模口径。交易所规则确认开盘集合竞价决定当日开盘价；常见分钟 K 线实现也会把集合竞价纳入第一根 K 线。若信号发生在开盘后，集合竞价已经是可观察信息，完全丢弃不够理想。

建议做一个数据层有界对照，不改 Label 和模型：

```text
旧口径：09:30 独立行丢弃
候选口径：将 09:30 集合竞价成交合并进第一根 09:31 bar
```

候选口径中：第一根 `open` 取 09:30 开盘价，`high/low` 取两行极值，`close` 取 09:31 收盘，`vol/amount` 求和。只能用 Development Valid 判断增量，不读取新 holdout。

## 仍未被本审计证明的部分

公开免费接口通常不提供 2025—2026 年完整历史逐分钟明细。本次通过日聚合验证了每个交易日的开、高、低、收、总成交量，但不能证明每一分钟内部的成交量分配和 OHLC 顺序都与交易所历史 Level-1 文件完全相同。

若要把“逐分钟源数据正确”提升到强证明，需要购买或调用交易所授权的历史分钟 K/快照产品，再对随机 50—100 只 PIT 股票逐分钟比对。上交所历史数据接口明确包含分钟 K 的 `DateTime/OpenPx/HighPx/LowPx/LastPx/Volume/Amount` 字段。

## 下一步建议

1. 先为 `N/S/R/R&S` 写语义单元测试，并版本化修复状态表；发布受影响股票日清单。
2. 冻结集合竞价处理口径，生成“保留旧口径”和“合并到首 bar”两份数据 parity 报告。
3. 将本脚本扩大到 60 只分层股票；如预算允许，再接交易所授权历史分钟源做逐分钟比对。
4. 在上述两项完成前，不应把弱模型结果归因于原始 OHLCV，也不建议直接开始新一轮全量训练。

## 外部依据

- [上交所交易规则：开盘/收盘集合竞价和连续竞价时段](https://www.sse.com.cn/lawandrules/sselawsrules2025/fund/trading/c/c_20260424_10817739.shtml)
- [上交所历史数据接口说明书：日 K 与分钟 K 字段](https://www.sseinfo.com/services/assortment/market/hqywwd/wdkfcsjk/c/10812328/files/7e7f11681df748a9a767f6c619cecbb4.pdf)
- [上交所确认贵州茅台 2025-12-19 除权除息](https://big5.sse.com.cn/site/cht/www.sse.com.cn/assortment/options/mnjyzxxx/c/c_20251219_10802193.shtml)
- [巨潮资讯：法定信息披露平台](https://www.cninfo.com.cn/new/disclosure/stock?plate=szse&stockCode=002594)
- [Yahoo Finance：贵州茅台历史行情](https://uk.finance.yahoo.com/quote/600519.SS/history/)
- [停复牌字段语义：S=停牌、R=复牌](https://datacube.foundersc.com/document/2?doc_id=214)
