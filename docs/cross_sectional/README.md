# 横截面排序路线

状态：`V1_V2_V3_120M_COMPLETE / V3_INCREMENTAL_PROMOTION_FAIL / MULTI_HORIZON_NOT_RUN`

本路线只研究同一信号时点合法股票之间的未来相对强弱。正式实验身份为
`cross_sectional_alpha_v1`，与 `absolute_return_*` 的配置、模型、checkpoint、artifact、门禁和报告
完全隔离；两条路线只共享经过哈希固定的只读基础事实。

## 冻结研究问题

```text
严格T-1的5%–15%平均换手率PIT池
  → 简单分钟量价序列 + PIT池/行业状态 + T-1慢变量
  → 预测未来股票池相对收益
  → 同一signal time横截面排序
  → Rank IC、Top-side与跨月稳定性验收
```

主目标为：

```text
个股未来毛收益 − 同时点完整合法5%–15% PIT池未来收益中位数
```

绝对毛收益只用于验证预测Top组是否真正为正；相对分数的符号不得表述为股票绝对涨跌。

## 实施顺序

1. 从只读基础provider构造小型overlay：PIT池1分钟平均收益、上涨宽度、各horizon池收益中位数、
   T-1单日换手率及完整身份审计。
2. 在120分钟目标上完成zero、Train mean/median、5分钟momentum/reversal和streaming Ridge基线。
3. 完成Label复算、小样本过拟合、shuffled-label多seed与initialization-only sanity check。
4. 训练单头Tiny PatchTST；每250 step评价完整固定Valid，保存最佳checkpoint并生成仓库强制产物。
5. 冻结该checkpoint，分别评价February和March时间迁移。
6. 只有120分钟实验通过全部continuation gate，才训练共享60/120/240分钟模型。

## Feature原则

Feature保持少量、简单且有交易含义。分钟序列包含价格行为、动量、VWAP偏离、波动、量额状态、
PIT池状态和行业状态；慢变量包含T-1趋势、波动、换手率、市值与有效日期行业编码。不成套加入
MACD/KDJ/RSI，不堆叠大量重复窗口，不静默引入资金流、Level-2或逐笔数据。

完整机器合同见
[`examples/cross_sectional_alpha_v1/config.json`](../../examples/cross_sectional_alpha_v1/config.json)。

## 评价与诊断

主指标为逐signal time Rank IC，经交易日等权后报告均值、ICIR与交易日block bootstrap；同时报告
Top10%-Middle、Top20%-Middle、Top10实际绝对毛收益、precision/lift、分层单调性和Top/Middle/Bottom
分开贡献。

每次训练必须执行仓库既有诊断闭环：全套简单基线、逐步Train/Valid曲线、逐头分布日志、Label复算、
小样本记忆、shuffled-label null、日期/分钟/行业/换手率/市值分组、Train/Valid Feature漂移和完整
lookback位置缺失率。正式训练产物同时受
[`TRAINING_ARTIFACT_POLICY.md`](../TRAINING_ARTIFACT_POLICY.md)约束。

本路线不包含策略、回测、仓位、成本、订单或实盘。

实现审计发现PIT池1分钟收益中位数在Train人口中的IQR为0（大量股票一分钟价格不变），因此市场状态
字段在首轮scaler拟合前单变量改为PIT池1分钟平均收益；相对收益Label仍严格减PIT池未来收益中位数。

## V1结果

120分钟模型在January选模期将逐日Rank IC从Ridge的`0.07775`提高至`0.08674`，February和March
分别为`0.06935`和`0.08887`，三个时期的交易日block-bootstrap下界均为正。但February未超过Ridge且
Top10−Middle为负，March虽然相对排序改善，Top10绝对毛收益仍为负。因此预注册continuation gate失败，
共享60/120/240模型未训练。完整结果见
[`STAGE1_120M_REPORT.md`](../cross_sectional_alpha_v1/STAGE1_120M_REPORT.md)。

## V2与V3结果

V2在相同120分钟目标上引入行业共同成分头、个股残差头与pairwise loss；January、
February、March的日Rank IC分别为`0.08724/0.06824/0.09310`，但February Top10/Top20相对中部
仍为负。详见[`V2 TRAINING_REPORT.md`](../cross_sectional_alpha_v2/TRAINING_REPORT.md)。

V3保留V2架构，新增8项相对化、路径形状、日内异常度与价格冲击特征。三个时间块的Rank IC
均小幅高于V2，但February Top10−Middle仍为`-0.000185`，未通过尾部稳定性门。详见
[`V3 TRAINING_REPORT.md`](../cross_sectional_alpha_v3/TRAINING_REPORT.md)。

因此V1–V3共同证明：现有OHLCVA信息对宽截面排序有稳定正信号，但尚不足以支撑稳定的
Top-tail选择。本PR保留完整证据链，不把终止实验表述为可投产模型。
