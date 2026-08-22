# Absolute Return Direct V1 数据修复后根因报告

## 1. 最终判断

结果差不是单一原因，而是两层问题叠加：

1. 旧 April/May provider 确有严重数据管线错误，旧报告不能再作为干净的模型证据；
2. 修复后冻结模型仍失败，且 April 在长 horizon 上出现明显反向关系，因此模型的核心问题是跨期因子收益不稳定、当前信息集不足，而不是单纯训练轮数或超参数。

当前证据下的责任权重建议为：

| 原因 | 权重 | 证据 |
|:--|--:|:--|
| estimand/因子收益跨状态不稳定 | 45% | March 有效、April 强反转、May 仅接近随机；期限越长反转越强 |
| 当前信息集不足 | 25% | 主要仍是 OHLCVA 滚动摘要；5m AUC 在 April/May 都约 50% |
| 历史数据/评估管线缺陷 | 25% | PM Label 全零、Development 错用 stride=5、慢特征历史截断、公司行动与 rolling-origin purge 不完整 |
| PatchTST 容量与常规调参 | 5% | step/epoch、多时钟、分解模型均未解决跨期符号翻转 |

## 2. 已确认并修复的数据问题

| 问题 | 旧行为 | corrected 行为 |
|:--|:--|:--|
| 官方分钟轴 | April/May 自建 `09:31/13:01` 窗口，与 canonical 轴错一分 | 全部只调用 canonical `09:30/13:00` 轴 |
| grid/loader | 样本 grid、Qlib signal 标志、loader reference 分别计算 | 共用一个 legal-state 实现；stride=1 用 `sample_present` 精确取样 |
| Development stride | 实际仍是 1-in-5、48 状态/日 | stride=1，合法且可形成 entry 的状态全部保留 |
| 午后 Label | April/May PM 七个 head 全为零 | AM/PM 七个 head 均有数百万有效 Label |
| 慢特征 | 只传 replay 月份日期，MA20/vol20 覆盖曾低至约 26%/22% | 完整历史日历；April 约 99%，May 约 93%（其余为主动 quarantine） |
| 复权 | `close_cny` 直接滚动，跨除权会产生伪收益 | 仅使用信号前已生效的 factor ratio 做 PIT 前复权 |
| 未决公司行动 | April 未完整屏蔽 | 动态历史 reset；慢特征 fail-closed；跨事件 Label 逐 head 失效 |
| rolling-origin purge | Jan/Feb H480 分别有 93,798/96,532 条 Label 越过本 origin Train 末端 | 按每个 origin、每个 horizon 的 target-end 和 available-index 重做 mask，越界数均为 0 |
| raw bar | replay provider 的 OHLCVA/bar_available 曾全零 | April raw bar 覆盖 100%，May 99.979% |

硬门结果：

| Period | grid=loader | Slow price coverage | Industry | Raw bar |
|:--|--:|--:|--:|--:|
| April | 5,886,117 / 5,886,117 | 99.05%—99.59% | 99.535% | 100.000% |
| May | 4,453,091 / 4,453,091 | 92.80%—93.39% | 99.327% | 99.979% |

April 公司行动跨越屏蔽随 horizon 增加：5/15/30/60/120/240/480m 分别为 24/104/224/463/934/1,952/4,308 条。

## 3. 冻结 checkpoint 在干净数据上的结果

March 是原冻结人口的 canonical parity 控制；April/May 使用 corrected provider、Development stride=1、同一 checkpoint 和同一 Train scaler。没有训练或 checkpoint 选择。

| Period | ACC | BAcc | MCC | AUC | Pearson | Rank IC | Spread | RMSE skill |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| March control | 50.25% | 51.16% | +0.0247 | 52.91% | +0.0570 | +0.0717 | +0.004050 | +0.231% |
| April corrected | 46.55% | 46.15% | -0.0797 | 44.12% | -0.1659 | -0.1346 | -0.016405 | -1.503% |
| May corrected | 49.00% | 48.52% | -0.0292 | 47.73% | -0.0178 | +0.0173 | -0.001662 | -0.231% |

April 的 AM/PM AUC 为 44.68%/43.52%，May 为 47.57%/47.87%。因此失败不是单独由午后数据造成。

### Horizon 细分

| H | April ACC | April AUC | April Rank IC | May ACC | May AUC | May Rank IC |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 52.27% | 50.09% | +0.0055 | 53.67% | 49.90% | +0.0285 |
| 15 | 52.05% | 49.26% | -0.0096 | 52.48% | 49.63% | +0.0325 |
| 30 | 48.60% | 48.29% | -0.0340 | 49.68% | 49.12% | +0.0302 |
| 60 | 47.01% | 46.71% | -0.0829 | 48.82% | 48.92% | +0.0296 |
| 120 | 45.35% | 44.19% | -0.1545 | 48.64% | 48.33% | +0.0213 |
| 240 | 41.80% | 38.51% | -0.2660 | 46.77% | 46.09% | -0.0001 |
| 480 | 38.76% | 31.79% | -0.4005 | 42.91% | 42.10% | -0.0207 |

5m 的 ACC 看似超过 52%/53%，但 AUC 约 50%，说明主要是阈值和类别比例效果，不是稳定的双向区分能力。April 长 horizon 的 AUC/Rank IC 随期限单调恶化，是状态翻转而不是随机小噪声。简单把预测乘以 -1 也不可部署：它会改善 April，却不能保证 May 或未来状态继续反向。

## 4. 为什么别人“同路线”能有 60%

只有在以下合同完全一致时，60% 才可比较：

- 同一股票池、同一时点覆盖率和同一 horizon；
- 同一绝对收益/超额收益/横截面排序目标；
- 同一 entry/exit、零收益处理和公司行动规则；
- 严格时间外切分，重叠 Label 按目标结束时间 purge；
- 同时报告 ACC、balanced ACC、AUC、MCC、上下行召回和覆盖率；
- 不使用当天收盘、全日统计、未来复权因子或随机切分；
- 不只报告高置信子集、单边行情、多数类 ACC 或挑选后的最好月份。

常见的“60%”来源并不等价：预测市场共同方向比全市场逐股票绝对方向容易；只覆盖 5%—10% 高置信样本比全样本容易；原始 ACC 可被类别失衡抬高；随机切分会让高度重叠的分钟 Label 泄漏；在同一测试月反复调参会形成选择偏差。若对方不能给出上述合同和逐期明细，不能把其 60% 当成当前模型应达到的直接基准。

## 5. 下一步建议

1. 不继续调 epoch、容量、dropout 或普通正则，也不因 April 反向而直接翻转预测。
2. 先与“60% 实验”做逐项合同对齐和可复现代码审计；重点看覆盖率、切分、Label 重叠、AUC/BAcc 与未来信息。
3. 把 horizon 分为 `5–60 / 120 / 240–480` 做诊断和稳健选择，但每组 checkpoint 必须同时通过多个相邻 Development 块的同号门。
4. 5–60m 若继续，应加入真正新增的信息（逐笔/Level-2、主动成交、价差、队列/订单流）；现有价量滚动变换已接近信息上限。
5. 120–480m 应加入市场/行业状态、指数/ETF/期指等共同状态信息，并研究 factor-neutral 或 residual target 作为诊断；最终产品仍可输出绝对收益。
6. 对高度重叠 Label 使用非重叠抽样或有效样本权重，不能把九百万行等同于九百万独立监督信号。
7. 研究门先看跨块 AUC/BAcc、Rank IC/spread 同号、校准和置信区间；65% 全样本 ACC 只能保留为最终产品门，不应通过反复调参强行追逐。

当前不应恢复训练。下一项有价值的工作是冻结一个小型、可证伪的“状态稳定性 + 新信息增量”实验合同，而不是 V1 上继续优化模型。

## 6. 边界与证据

- 未训练、未 checkpoint 选择、未 scaler fit、未 refit；
- 未读取 June 及以后；
- 未执行策略、回测、交易或远端推送；
- 旧 provider、旧报告和旧预测均保留为历史证据，新结果使用独立版本化目录。

机器证据位于：

- `artifacts/absolute_return_grouped_clocks_v1/replay_repair_v2/data_repair_evidence.json`
- `artifacts/absolute_return_grouped_clocks_v1/replay_repair_v2/april_corrected_evaluation/metrics.json`
- `artifacts/absolute_return_grouped_clocks_v1/replay_repair_v2/may_corrected_evaluation/metrics.json`
