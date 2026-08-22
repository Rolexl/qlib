# feat: add cross-sectional alpha V1-V3 experiments

## PR概述

本PR引入一条与绝对收益预测完全隔离的横截面排序研究路线，并提交
`cross_sectional_alpha_v1`至`cross_sectional_alpha_v3`的实现、配置、诊断、测试和实验报告。

研究目标不是判断股票是否绝对上涨，而是在同一signal time，对合法PIT股票池中的股票预测未来相对强弱并排序。
本PR保留完整的成功与失败证据：V1证明现有信息具有稳定的宽截面排序信号；V2检验行业共同成分与个股残差
分解；V3检验相对化、路径形状、日内异常度和价格冲击特征。三个版本都没有通过Top-tail跨月稳定性门，
因此没有训练共享多horizon模型，也不把任何结果表述为可投产模型。

## 冻结研究问题

主目标为：

```text
个股未来120分钟毛收益
− 同一signal time合法PIT股票池未来收益中位数
```

模型输出只用于同一时点股票之间的横截面排序。绝对毛收益仅作为Top组真实性诊断，不参与主目标定义；
相对分数为正不代表股票绝对上涨，也不能直接解释为交易信号。

## 数据与时间协议

### PIT股票池

- 范围：沪深主板；
- 换手率字段：自由流通换手率；
- 计算方式：严格T-1、过去60个完整交易日算术平均；
- 最少有效观测：50个交易日；
- 入池区间：闭区间5%–15%；
- 股票池身份每日更新；
- 股票即使当日不在PIT池中，合法历史分钟数据仍可作为lookback；
- 不进行随机股票抽样。

### 时间切分

| 用途 | 时间范围 |
|:--|:--|
| Train | 2025-07-01至2026-01-05 |
| Checkpoint Select Valid | 2026-01-05至2026-02-02 |
| Frozen February Transfer | 2026-02-02至2026-03-02 |
| Frozen March Transfer | 2026-03-02至2026-04-01 |

February和March始终使用January Valid选出的同一个冻结checkpoint。本实验没有随机切分、没有读取April及以后
数据，也没有执行refit、策略、回测、仓位、订单或交易。

## V1：横截面排序基础模型

V1使用12项分钟动态特征、5项严格T-1慢变量、有效日期行业编码、480分钟lookback和120分钟单目标。

### V1输入特征

分钟动态特征：

- 个股1分钟收益；
- 个股5分钟收益；
- 个股20分钟VWAP偏离；
- 个股20分钟高低价振幅；
- 个股20分钟实现波动率；
- 个股20分钟成交量异常；
- 个股20分钟成交额异常；
- PIT池1分钟平均收益；
- PIT池1分钟上涨宽度；
- 行业5分钟收益中位数；
- 行业1分钟上涨宽度；
- 行业20分钟成交额异常中位数。

严格T-1慢变量：

- 5日收益；
- MA20偏离；
- 20日波动率；
- T-1换手率；
- 对数市值；
- 有效日期行业编码。

### V1模型与训练参数

- Tiny PatchTST；
- Lookback：480分钟；
- Patch length：30；
- Patch stride：15；
- `d_model=64`；
- Transformer层数：2；
- Attention heads：4；
- Dropout：0.1；
- Loss：Train-only标准化后的Huber；
- 8 GPU BF16；
- 单卡batch 128、global batch 1024；
- 总训练步数：9898；
- 每250 step评估完整固定Valid；
- 选择指标：逐交易日等权Rank IC，同时要求Top20−Middle为正；
- 最佳checkpoint：step 7750。

### V1结果

| 时间段 | Rank IC | Ridge Rank IC | Rank IC增量 | Top10−Middle | Top10绝对收益 |
|:--|--:|--:|--:|--:|--:|
| January Valid | 0.08674 | 0.07775 | +0.00899 | +0.0489% | +0.1835% |
| February | 0.06935 | 0.08264 | −0.01329 | −0.0187% | +0.0922% |
| March | 0.08887 | 0.05835 | +0.03052 | +0.1001% | −0.1385% |

V1在三个时间块均保持正Rank IC及正交易日block-bootstrap下界，说明存在可重复的宽截面排序能力。
但是February Rank IC低于Ridge、February Top10−Middle为负，March Top10绝对收益也为负。

正式结论：

```text
FAIL_STAGE1_STOP_BEFORE_SHARED_MULTI_HORIZON
```

因此没有训练共享60/120/240分钟模型。

## V2：行业共同成分与个股残差分解

V2保持V1的股票池、时间切分、基础特征和PatchTST容量不变，将120分钟相对收益拆成：

```text
行业共同成分
+ 个股相对行业残差
= 个股相对PIT池收益
```

模型增加行业共同成分头、个股行业残差头、最终相对收益约束和同signal time pairwise ranking loss。

Loss结构为：

```text
最终相对收益Huber × 1.0
+ 行业共同成分Huber × 0.5
+ 个股残差Huber × 0.5
+ Pairwise logistic loss × 0.2
```

### V2结果

| 时间段 | Rank IC | Ridge Rank IC | Rank IC增量 | Top10−Middle | Top20−Middle |
|:--|--:|--:|--:|--:|--:|
| January Valid | 0.08724 | 0.07775 | +0.00949 | +0.0433% | +0.0327% |
| February | 0.06824 | 0.08264 | −0.01440 | −0.0217% | −0.0073% |
| March | 0.09310 | 0.05835 | +0.03475 | +0.0915% | +0.0875% |

行业分解改善了March排序，并使行业内残差Rank IC在三个时间块均保持正置信下界，但没有修复February尾部
翻转。Valid pairwise loss仅由随机水平`log(2)=0.6931`下降到约`0.687`，学到的排序边际仍然较弱。

正式结论：

```text
FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL
```

## V3：OHLCVA特征重构

V3保持V2的PIT人口、120分钟目标、时间切分、双头结构、Loss、seed、优化器和checkpoint选择规则，
唯一主要变化是增加8项因果分钟特征，将动态通道从12项扩展到20项。

### V3新增特征

1. `stock_minus_industry_return_20`：20分钟个股收益减同行业PIT股票收益中位数；
2. `stock_minus_pool_return_60`：60分钟个股收益减完整PIT池收益中位数；
3. `amount_20_industry_percentile`：20分钟成交额在同行业截面中的百分位；
4. `same_minute_t1_abnormal_amount`：当前成交额相对过去20个完整交易日同分钟位置的median/IQR异常度；
5. `signed_trend_consistency_20`：20分钟价格路径的趋势方向乘路径拟合R²；
6. `upside_downside_realized_vol_log_ratio_20`：20分钟上行与下行实现半方差的稳健对数比；
7. `price_impact_proxy_20`：20分钟收益幅度相对成交额异常度的价格冲击代理；
8. `jump_concentration_20`：窗口最大单分钟绝对收益占整体实现波动的比例。

这些特征在分钟`t`只使用`t`及以前的OHLCVA数据，没有使用未来Label、资金流、`buy_amount`、主动买卖方向、
逐笔成交或Level-2盘口信息。

### V3数据、模型与训练参数

- Train：6,666,739条；
- January Valid：914,119条；
- February：644,789条；
- March：1,131,334条；
- Backbone与V2相同；
- 固定seed：`20260822`；
- 8 GPU BF16；
- 单卡batch 128、global batch 1024；
- 每卡8个DataLoader worker；
- AdamW，峰值学习率`1e-4`；
- 5%线性warmup，随后cosine降至0；
- Weight decay：0.01；
- Gradient clip：1.0；
- 一epoch 9898 optimizer steps；
- 每250 step评估完整January Valid；
- 最佳checkpoint：step 7750。

### V3结果

| 时间段 | V3 Rank IC | V2 Rank IC | V3−V2 | Ridge Rank IC | Top10−Middle | Top20−Middle |
|:--|--:|--:|--:|--:|--:|--:|
| January Valid | 0.08897 | 0.08724 | +0.00173 | 0.07775 | +0.0390% | +0.0303% |
| February | 0.07268 | 0.06824 | +0.00444 | 0.08264 | −0.0185% | −0.0051% |
| March | 0.09463 | 0.09310 | +0.00153 | 0.05835 | +0.1069% | +0.0953% |

新增特征在三个时间块均带来小幅正Rank IC增量，说明相对化、路径形状、异常度和价格冲击包含少量新增信息。
但February Rank IC仍低于Ridge，Top10−Middle和Top20−Middle仍为负；March相对Top组为正，但Top10绝对
收益均值仍为负。

正式结论：

```text
FAIL_V3_120M_NO_INCREMENTAL_PROMOTION_NO_APRIL
```

## Sanity Check与诊断闭环

V1–V3实现包含：

- zero prediction；
- Train mean/median；
- 5分钟momentum和reversal；
- streaming Ridge；
- RMSE skill；
- RMSE、MAE、ACC、BAcc、MCC、AUC；
- Pearson、Rank IC、Top10/Top20 spread；
- 每日指标和交易日block bootstrap；
- Label独立复算；
- 固定小样本过拟合；
- shuffled-label多seed null distribution；
- initialization-only对照；
- 日期、分钟位置、行业、换手率和市值分组；
- Train/Valid特征漂移；
- 完整lookback位置缺失率；
- 每250 step完整固定Valid；
- best/latest checkpoint；
- Train/Valid loss曲线和分头loss曲线。

关键sanity check结果：

- Label复算100/100逐位一致；
- 固定512样本、关闭dropout后，Huber由0.7613下降到约`1.64e-5`；
- 10-seed shuffled-label没有发现可重复的稳定泄漏方向；
- V3固定512样本的小样本过拟合在step 1100通过；
- 8卡checkpoint resume逐值一致。

因此当前失败不能简单归因于明显Label错误、模型无法优化或稳定数据泄漏。

## 训练产物规则

所有正式训练必须生成：

- `loss_curve.json`；
- `TRAIN_VALID_LOSS_CURVE.png`；
- `PER_HEAD_TRAIN_VALID_LOSS_CURVES.png`；
- best/latest checkpoint；
- 最佳checkpoint分组指标；
- 机器可读manifest；
- 训练报告。

本PR只提交代码、配置、测试、报告和代表性曲线，不提交原始或派生市场数据、Qlib bin、Feature overlay、
checkpoint、optimizer state、完整预测、大型CSV或artifact运行目录。

## 测试与提交检查

执行：

```bash
pytest -q \
  tests/cross_sectional_alpha_v1 \
  tests/cross_sectional_alpha_v2 \
  tests/cross_sectional_alpha_v3
```

结果：

```text
23 passed, 1 skipped
```

跳过项需要本地治理数据文件完成source identity复核。治理数据存在时会自动执行，但数据本身不进入Git。
同时通过Python compile check、Git diff whitespace check、Qlib新增库代码格式检查以及未使用/未定义变量检查。

## 综合结论

V1–V3共同支持以下判断：

1. 当前PIT池、Label和OHLCVA信息对120分钟宽截面排序具有稳定正信号；
2. PatchTST能够学习Ridge之外的部分非线性信息，但增量存在时间状态依赖；
3. 行业共同成分与个股残差分解没有修复February尾部翻转；
4. 8项特征重构带来了跨三个时间块方向一致的小幅Rank IC增量；
5. 宽截面Rank IC为正不等于Top-tail稳定，也不等于绝对收益预测有效；
6. 继续增加PatchTST层数、宽度、epoch或堆叠同源滚动指标缺乏证据；
7. 当前结果不能直接转化为策略、仓位或交易模型；
8. 如果继续横截面路线，应优先引入真正新增且PIT可审计的信息，例如逐笔、盘口订单流、集合竞价和事件状态。

本PR的价值是提交一条可复核的横截面研究基础设施和完整负结果证据链，防止后续重复已经被否定的模型扩容、
训练延长或同源特征堆叠。

## 版本结论汇总

| 版本 | 主要变化 | 正面证据 | 终止原因 | 正式状态 |
|:--|:--|:--|:--|:--|
| V1 | 120m横截面基础模型 | 三个月Rank IC和block下界均为正 | February弱于Ridge且尾部为负 | `FAIL_STAGE1_STOP_BEFORE_SHARED_MULTI_HORIZON` |
| V2 | 行业头、个股残差头、pairwise loss | January/March改善，行业内Rank IC稳定为正 | February Top10/Top20仍为负 | `FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL` |
| V3 | 新增8项OHLCVA重构特征 | 三个月Rank IC均小幅高于V2 | February尾部仍未翻正 | `FAIL_V3_120M_NO_INCREMENTAL_PROMOTION_NO_APRIL` |
