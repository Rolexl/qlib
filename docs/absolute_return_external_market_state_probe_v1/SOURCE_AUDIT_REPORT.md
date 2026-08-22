# External ETF market-state source audit

状态：`RESEARCH_PROBE_SOURCE_PASS / FORMAL_GOVERNED_SOURCE_NOT_ADMITTED / NO_TRAINING_RUN`

## 1. 结论

已从公开网络取得并固定一套可用于零成本研究探针的中国 ETF 1 分钟数据。目标研究窗口
`[2025-04-01, 2026-04-01)`内，七只 ETF 均覆盖项目官方轴的全部 242 个交易日；逐文件基础数值、
时间键和 09:30 集合竞价合并审计通过。

该来源仍不能作为正式受治理行情源：上游没有披露 provider-level provenance，ETF release 明确不声称
独立多源交叉验证，也不提供复权因子。因此本轮只接受它用于
`absolute_return_external_market_state_probe_v1`，不授权替换既有正式源、读取 April 以后评测集或解释为
生产数据。

## 2. 固定身份

- Source: `neigezhu/china-etf-1min-ohlcv`
- Pinned revision: `4b7e48c1e8265cc7d25baee55879dd5bbb24f74d`
- License: `Apache-2.0`
- External root: `/data1/lxl/workspace/datasets/.tmp/dataset/huggingface/neigezhu/china-etf-1min-ohlcv/4b7e48c1e8265cc7d25baee55879dd5bbb24f74d`
- Upstream files: 7 Parquet + metadata + README/LICENSE，约 54.8 MB
- Upstream file-set root: `e70d312ec4ee42817149dbf656ac72392893bffbff817f06ea3d11840b794dbf`
- Download manifest: `DOWNLOAD_MANIFEST.json`

## 3. 覆盖情况

| ETF | 全历史行数 | 全历史范围 | 研究窗口交易日 | 原始 bars/日 | 研究窗口缺日 |
|---|---:|---|---:|---:|---:|
| 510050 | 681,307 | 2015-01-05—2026-08-20 | 242 | 241 | 0 |
| 510210 | 681,307 | 2015-01-05—2026-08-20 | 242 | 241 | 0 |
| 510300 | 681,307 | 2015-01-05—2026-08-20 | 242 | 241 | 0 |
| 510500 | 681,066 | 2015-01-05—2026-08-20 | 242 | 241 | 0 |
| 588000 | 337,159 | 2020-11-16—2026-08-20 | 242 | 241 | 0 |
| 159845 | 315,228 | 2021-03-31—2026-08-20 | 242 | 241 | 0 |
| 159915 | 681,307 | 2015-01-05—2026-08-20 | 242 | 241 | 0 |

上游记录的唯一全历史缺日是 `510500 / 2015-04-14`，不在本实验窗口内。

## 4. 数值和分钟轴审计

七个文件全部满足：

- timestamp 非空、严格升序、无重复；
- OHLC、volume、turnover 全部 finite；
- 价格为正，volume/turnover 非负；
- `high >= max(open, close, low)` 且 `low <= min(open, close, high)`；
- 研究窗口每个交易日固定 241 行：`09:30` auction row，加 `09:31—11:30` 与
  `13:01—15:00` 共 240 行；
- 研究窗口全部 `09:30` 行具有正价格、正成交量和正成交额；
- 使用既有 `ACOT_MERGE_0930_INTO_0931_V2` 因果规则，将 09:30 聚合进 09:31 后，每日严格
  240 行；转换后的全部 58,080 个时间标签与项目官方 `minute_window_end` 逐位相同。

这意味着ETF源能够无猜测地映射到现有官方分钟轴。转换后仍须沿用既有 `feature_ready_time`，不能在
bar 完成前向模型暴露数值。

## 5. 独立日线抽查

2026-08-22 通过 Yahoo Finance 日线接口，对 `510050/510300/510500/159915` 的完整 242 个研究日
进行了日期连接。四个标的均连接 242/242 日；收盘价和成交量在 241/242 行达到浮点容差，剩余行为
对照端空值/特殊行。开盘或最高/最低价存在极少量额外差异，符合分钟合成口径仍需正式数据源复核的
判断。

该抽查只能证明公开源并非明显错位或伪造，不能替代交易所、Tushare、JQData或原供应商的正式
交叉验收。

## 6. 下一步边界

研究探针首批只使用 `510050/510300/510500`，它们分别代表大盘、宽基和中盘状态。保持既有市场共同
收益 target、rolling origins、seed、模型容量、baseline 与 gate 不变；唯一信息增量是外部ETF分钟
序列。`588000/159845/159915` 暂不进入首轮，以免同时引入成长/科创风格变化。

在新合同和派生特征审计完成前不启动训练。若ETF探针不能稳定胜过无信息基线，不因单月结果购买
更多数据；若通过，再接入可审计的指数和 IF/IH/IC/IM 原始合约分钟数据进行独立增量验证。
