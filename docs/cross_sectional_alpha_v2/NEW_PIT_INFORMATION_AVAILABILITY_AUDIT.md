# 横截面120m新增PIT信息可用性审计

结论：`NO_GENUINELY_NEW_STOCK_LEVEL_PIT_FAMILY_READY_FOR_TRAINING`。本次只做数据可用性、时间语义和实际PIT人口覆盖审计，没有使用未来收益，
没有训练或晋升模型。

## 候选信息族结论

| family                           | local_source_available   | PIT_semantics_ready   | genuinely_new_vs_current_features   | training_ready   | decision                                                   |
|:---------------------------------|:-------------------------|:----------------------|:------------------------------------|:-----------------|:-----------------------------------------------------------|
| transaction_and_orderbook_flow   | False                    | False                 | True                                | False            | BLOCKED_SOURCE_ABSENT                                      |
| opening_auction_state            | True                     | True                  | False                               | False            | EARNED_UNIVARIATE_PROBE_ONLY_SAME_OHLCVA_SOURCE            |
| limit_halt_resume_state          | True                     | False                 | False                               | False            | CURRENT_DAY_OFFICIAL_STATE_NOT_INTRADAY_AUTHORIZED_T1_ONLY |
| general_announcement_events      | False                    | False                 | True                                | False            | BLOCKED_GENERAL_EVENT_SOURCE_ABSENT                        |
| accepted_corporate_action_events | True                     | True                  | True                                | False            | NARROW_EVENT_SUBSET_DIAGNOSTIC_ONLY                        |
| external_index_etf_state         | True                     | False                 | True                                | False            | SECONDARY_REGIME_SOURCE_REQUIRES_SEPARATE_IDENTITY_AUDIT   |

## 实际5%—15% PIT人口覆盖

| segment      |   population_symbol_days |   population_signal_rows |   auction_row_coverage |   auction_valid_price_coverage |   auction_informative_coverage |   t1_daily_PIT_coverage |   t1_status_coverage |   t1_suspended_rate |   t1_ST_rate |   t1_delisting_risk_rate |
|:-------------|-------------------------:|-------------------------:|-----------------------:|-------------------------------:|-------------------------------:|------------------------:|---------------------:|--------------------:|-------------:|-------------------------:|
| train        |                   148337 |                  6666739 |               1.000000 |                       1.000000 |                       0.999373 |                1.000000 |             1.000000 |            0.000243 |     0.000000 |                 0.000000 |
| select_valid |                    20826 |                   914119 |               1.000000 |                       1.000000 |                       0.999808 |                1.000000 |             1.000000 |            0.000096 |     0.000000 |                 0.000000 |
| february     |                    14296 |                   644789 |               1.000000 |                       1.000000 |                       0.998811 |                1.000000 |             1.000000 |            0.000210 |     0.000000 |                 0.000000 |
| march        |                    25020 |                  1131334 |               1.000000 |                       1.000000 |                       0.999161 |                1.000000 |             1.000000 |            0.000080 |     0.000000 |                 0.000000 |

## 集合竞价分布

| segment      | field                                      |   count |      mean |      std |       p01 |       p25 |    median |      p75 |      p99 |
|:-------------|:-------------------------------------------|--------:|----------:|---------:|----------:|----------:|----------:|---------:|---------:|
| train        | auction_gap_to_T_minus_1_close             |  148337 | -0.000794 | 0.012292 | -0.040271 | -0.004739 |  0.000000 | 0.002981 | 0.037571 |
| train        | auction_volume_over_T_minus_1_daily_volume |  148337 |  0.010167 | 0.063639 |  0.000540 |  0.003043 |  0.005223 | 0.009228 | 0.069357 |
| train        | auction_amount_over_T_minus_1_market_cap   |  148337 |  0.000521 | 0.001612 |  0.000006 |  0.000063 |  0.000148 | 0.000378 | 0.006831 |
| select_valid | auction_gap_to_T_minus_1_close             |   20826 | -0.000597 | 0.013616 | -0.038618 | -0.005681 | -0.000585 | 0.003086 | 0.048404 |
| select_valid | auction_volume_over_T_minus_1_daily_volume |   20826 |  0.011443 | 0.084547 |  0.000804 |  0.003383 |  0.005640 | 0.009624 | 0.074825 |
| select_valid | auction_amount_over_T_minus_1_market_cap   |   20826 |  0.000618 | 0.001711 |  0.000012 |  0.000091 |  0.000203 | 0.000492 | 0.007510 |
| february     | auction_gap_to_T_minus_1_close             |   14296 |  0.000613 | 0.013879 | -0.043441 | -0.004893 |  0.000000 | 0.006127 | 0.039118 |
| february     | auction_volume_over_T_minus_1_daily_volume |   14296 |  0.015038 | 0.171330 |  0.000580 |  0.003284 |  0.005669 | 0.009973 | 0.079685 |
| february     | auction_amount_over_T_minus_1_market_cap   |   14296 |  0.000523 | 0.001732 |  0.000006 |  0.000065 |  0.000150 | 0.000372 | 0.006826 |
| march        | auction_gap_to_T_minus_1_close             |   25020 | -0.002389 | 0.016092 | -0.044226 | -0.011480 | -0.001732 | 0.005205 | 0.040660 |
| march        | auction_volume_over_T_minus_1_daily_volume |   25020 |  0.010805 | 0.069819 |  0.000588 |  0.003741 |  0.006652 | 0.011459 | 0.058822 |
| march        | auction_amount_over_T_minus_1_market_cap   |   25020 |  0.000505 | 0.001394 |  0.000007 |  0.000076 |  0.000180 | 0.000427 | 0.005803 |

## 公司行动事件覆盖

| segment      |   population_symbol_days |   action_flag_symbol_days |   action_flag_fraction |
|:-------------|-------------------------:|--------------------------:|-----------------------:|
| february     |                    14296 |                       135 |               0.009443 |
| march        |                    25020 |                        48 |               0.001918 |
| select_valid |                    20826 |                       291 |               0.013973 |
| train        |                   148337 |                      5411 |               0.036478 |

## 解释

- 本地数据根没有发现逐笔成交、委托、订单队列或盘口快照文件；仓库里的orderbook示例代码不是数据。
- 09:30集合竞价行覆盖通过，但它来自当前同一OHLCVA源，并且其信息已经部分混入现有首分钟bar，
  因而只能获得一个不训练的单变量增量探针资格，不能称为“新增数据源”并直接训练V3。
- 日级状态表同日可用标记为false；T-1状态覆盖可以审计，但不能把事后确认的当日停牌、涨跌停价格
  偷渡进盘中样本。当前OHLCV可推导的零成交/锁价代理也不属于新增信息。
- 已接受事件表只有公司行动，不是全量公告/新闻；可做稀疏事件诊断，不能代表一般公告信息。
- 指数/ETF分钟数据本地存在，但它主要是共同市场状态，需另行固定标的、可得时点和缺失处理；对于
  当前“宽排序有效、Top tail不稳”的问题，其优先级低于股票级订单流。

## 下一步门槛

最优先行动是取得覆盖Train、January、February、March且带交易所时间戳的逐笔/盘口数据，然后冻结
schema、时区、撮合事件含义与signal-time截断规则。数据到位前不训练V3。若暂时无法取得，可先对
集合竞价三个状态变量做逐时点Rank IC、Top10/Top20 spread和5交易日block bootstrap探针；只有三段
方向一致且tail下界改善，才讨论是否把它作为显式状态输入。

本审计没有读取April及以后的模型人口、预测或收益；没有执行训练、多horizon、refit、策略、回测、
交易或远端推送。
