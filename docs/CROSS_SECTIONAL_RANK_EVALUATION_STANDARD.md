# 横截面 Rank 模型统一评测标准

版本：`cross_sectional_rank_evaluation_standard_v1.0.0`  
状态：`ACCEPTED_REPOSITORY_WIDE_CROSS_SECTIONAL_EVALUATION_RULE`  
适用范围：本仓库今后所有正式 `cross_sectional_*` 模型、基线与冻结迁移评测。

本标准继承既有收益回归基线闭环、方向诊断、逐日稳定性、Sanity Check和训练产物规则，并增加
横截面Rank任务特有的完整PIT人口、宽排序、Top-tail、同人口线性基线增量和Stable-Rank
checkpoint规范。它不追溯改变已经冻结的历史实验、checkpoint或结论。

## 1. 三层能力必须分开判定

任何Rank模型都必须分别给出三项verdict，禁止用其中一项替代另外两项：

1. `BROAD_RANKING`：模型能否对完整横截面形成稳定的相对排序；
2. `TOP_TAIL_SELECTION`：模型最高分区域能否稳定产生正的条件收益；
3. `RETURN_POINT_FORECAST`：若存在收益头，其原始数值输出能否胜过简单收益基线。

ACC、AUC、RMSE、Rank IC或某个月Top20单项漂亮，都不能单独把模型判为整体PASS。

## 2. 人口、时间和聚合身份

### 2.1 完整PIT人口优先

每个signal time必须先冻结当时可知的完整PIT人口并对全部成员打分：

```text
signal-time PIT population
  → full-population score percentile / TopK identity
  → future outcome observability mask
  → realized payoff metrics
```

- outcome observability只能决定哪些成员有真实Label可用于监督和收益统计；
- 禁止先删除未来不可观测、停牌、blocked或其他future-state成员，再重新计算score percentile或TopK；
- 每个预测行必须有唯一的`calendar_index + symbol_position`身份；
- population、Label、Feature、scaler、checkpoint和comparator必须有可验证SHA身份。

### 2.2 固定统计层级

所有横截面指标按以下顺序计算：

1. 在每个完整signal-time横截面计算Rank IC、score bucket和tail payoff；
2. 同一交易日内对signal-time指标等权平均；
3. 在评测segment内对交易日等权汇总；
4. 置信区间以有序交易日序列为bootstrap单位。

禁止把数百万股票分钟行直接混合计算一个全局IC或把股票行数更多的日期赋予更高权重。

### 2.3 时间角色

- `Train`：拟合模型、scaler和所有基线；
- `Select-valid`：唯一允许选择checkpoint、阈值和预注册基线超参数的时期；
- `Development replay`：冻结迁移诊断，不得反向改checkpoint或Loss；
- `Reserved/holdout`：只有新合同授权后才允许读取。

报告必须标明每个segment的角色。接触过的Development时期不得声称为blind test。

## 3. 强制基线

### 3.1 Rank主基线

每个正式Rank模型必须有一个完全同人口、同Label、同时间切分的`Rank-Ridge`：

- 只使用signal-time可观测Feature；
- 只在Train拟合；
- 超参数只在Select-valid按与候选模型相同的selector选择；
- 不得使用Development/holdout调alpha、Feature或score方向；
- 候选模型与Rank-Ridge必须在相同日期和相同target身份上进行配对比较。

模型只有稳定超过Rank-Ridge，才能声称序列模型或非线性模型带来增量。

### 3.2 可选收益头基线

若模型存在收益数值头，还必须报告：

- zero prediction；
- Train mean；
- Train median；
- signal-time `stock_ret_5` momentum；
- `stock_ret_5` reversal；
- Train-only Return-Ridge；
- 当期多数方向基线。

所有RMSE skill定义为：

\[
Skill=1-\frac{RMSE_{model}}{RMSE_{best\ preregistered\ baseline}}
\]

## 4. 强制指标

### 4.1 人口与完整性

每个segment必须报告：

- 交易日数、signal-time数、完整PIT人口行数；
- 每个signal人口数量的均值、P10/P50/P90、最小值和最大值；
- outcome-observed行数与覆盖率；
- Top10、Top20、Middle、Bottom10的覆盖率；
- 空bucket率及coverage低于80%的signal比例；
- 每日成员retention、人口行业HHI和市值/换手率分布；
- 非有限score、重复身份、target漂移和人口身份检查结果。

### 4.2 宽截面排序

Rank IC是每个signal内score与真实target的Spearman相关。必须报告：

- 日均Rank IC、日Rank IC中位数、标准差；
- `ICIR = mean(daily IC) / std(daily IC)`，不做未经说明的年化；
- Rank IC为正的交易日数和比例；
- Select-valid四个连续日期块的Rank IC；
- `Median(block IC) - 0.5 × MAD(block IC)`稳健Rank分数；
- Rank IC日期块bootstrap单侧95%下界和双侧95%区间；
- full-population score percentile与observed target percentile的相关性；
- Pearson IC作为收益数值线性相关的辅助诊断。

### 4.3 Top-tail

score bucket必须先在完整PIT人口上冻结。默认定义：

- Top10：`score_pct > 0.9`；
- Top20：`score_pct > 0.8`；
- Middle：`0.4 <= score_pct <= 0.6`；
- Bottom10：`score_pct <= 0.1`。

必须报告：

- Top10、Top20、Middle、Bottom10的真实相对收益；
- Top10−Middle、Top20−Middle、D10−D1，统一同时报告原始收益和bp；
- D1至D10收益曲线及decile monotonicity；
- Top10/Top20的winner lift和loser lift；
- `winner lift − loser lift`净方向捕获；
- Top10/Top20 outcome coverage、空bucket率和低coverage率；
- Top10−Middle和Top20−Middle的日期块bootstrap区间。

对于比例`K`，定义：

\[
WinnerLift_K=\frac{P(target\_pct>1-K\mid score\_pct>1-K)}{K}
\]

\[
LoserLift_K=\frac{P(target\_pct\le K\mid score\_pct>1-K)}{K}
\]

90%–95%、95%–97.5%、97.5%–100%等更细tail只能作为预注册诊断，禁止事后扫描band挑最优。

### 4.4 相对Rank-Ridge增量

候选模型减同人口Rank-Ridge必须按交易日配对报告：

- Rank IC差；
- Top10−Middle差；
- Top20−Middle差；
- 日均差、候选胜出日比例；
- 5交易日block bootstrap单侧95%下界和双侧95%区间；
- 两套score的Rank correlation；
- Top10/Top20 overlap和Jaccard。

人口或Label不一致的模型只能做系统级对照，禁止解释为纯模型增量。

### 4.5 方向诊断

Rank score的方向定义为：

\[
\hat z=1[score\_pct>0.5],\qquad z=1[target\_pct>0.5]
\]

必须报告ACC、Balanced ACC、AUC、MCC、上下半区Precision/Recall、预测上半区比例，以及逐日
BAcc/MCC。禁止直接用未经中心化的`raw score > 0`定义Rank方向。

若存在收益头，另以`prediction > 0`和`target > 0`报告收益方向ACC、多数类ACC、ACC增量、
BAcc、AUC、MCC、涨/跌召回和预测上涨率。两种方向口径不得混表或混名。

### 4.6 收益头点预测

若存在收益头，必须报告：

- RMSE、MAE、Huber、Bias；
- Pearson和Spearman；
- 相对每个预注册基线及最强基线的RMSE skill；
- prediction/target的均值、标准差、P1/P10/P50/P90/P99；
- `prediction_std / target_std`、prediction up rate和target up rate；
- 只在Train拟合的仿射校准前后指标，若合同授权校准；
- 每日RMSE、Bias、BAcc、MCC和相关性。

校准结果必须与raw输出分开，不能追溯改写raw point forecast verdict。

### 4.7 时间稳定性与分组

每个冻结checkpoint必须报告：

- Select-valid及所有已授权Development segment的逐日指标；
- 每月前半/后半、连续日期块、最差块和符号翻转次数；
- date、minute-slot、PIT industry、turnover band、market-cap quintile和volatility band；
- within-industry Rank IC、行业中性Rank IC与行业中性Top-tail；
- score对波动率、MA20 bias、市值、换手率、行业和Feature availability的暴露；
- 不同时期主要暴露的方向和幅度变化。

blocked/censored等future outcome状态只允许事后解释coverage，禁止进入Feature、PIT筛选或TopK重排。

## 5. 统计与多重检验

- 默认以交易日为重采样单位，预注册5交易日block、5,000次、固定seed；
- 新实验优先使用circular moving-block或stationary bootstrap，避免非循环block的边缘日期权重偏差；
- segment少于`2 × block length`时必须同时报告IID day、较短block和原block敏感性，并降低置信解释；
- comparator差异必须使用同日期配对bootstrap；
- 单侧95%下界只用于预注册的正向门，探索性指标同时给双侧区间；
- 多Feature、多band、多objective扫描必须报告检验族并使用Holm等预注册校正；
- 从多个Development实验中挑出的最好模型不得称为未经选择偏差的最终测试结果。

## 6. Checkpoint选择

今后横截面模型使用[Stable Cross-sectional Checkpoint Selector](cross_sectional_alpha_v8_objective_study/STABLE_SELECTOR_CONTRACT.md)：

1. checkpoint只使用固定Select-valid；
2. 整体日均Rank IC大于0；
3. 至少3/4连续日期块Rank IC大于0；
4. 整体Top20−Middle不小于0，但不最大化Top20；
5. 最大化`Median(block IC) − 0.5 × MAD(block IC)`；
6. 在精确block重采样one-SE范围内选最早step；
7. 无合格checkpoint时输出`NO_SELECTABLE_CHECKPOINT`，禁止fallback；
8. Top10只报告，不参与selector。

每个validation step必须保留逐日指标、4-block指标、selector状态和可恢复候选checkpoint。
Development、grouped metrics和暴露诊断均不得反向参与checkpoint选择。

## 7. 三层verdict

### 7.1 Broad Ranking

- `PASS`：所有预注册迁移segment的Rank IC均为正、方向不翻转，且日期块证据支持；
- `REAL_BUT_WEAK`：均值为正但置信下界或相对Ridge增量不足；
- `FAIL`：关键segment Rank IC非正、明显翻转或无selectable checkpoint。

### 7.2 Top-tail Selection

- `PASS`：所有预注册segment的Top20−Middle均为正，日期块证据支持，且未以同步提高loser lift换取winner lift；
- `UNSTABLE`：均值部分为正，但置信不足、跨期换号或极右尾不单调；
- `FAIL`：任一关键迁移segment Top20−Middle非正，或winner/loser同时被显著放大而无方向分离。

### 7.3 Return Point Forecast

- `PASS`：所有主时期相对最强预注册收益基线skill为正且日期块证据支持；
- `WEAK/CALIBRATION_ONLY`：相关性为正但raw RMSE skill不通过，或仅Train拟合校准后改善；
- `FAIL`：raw输出持续输给简单基线、尺度严重收缩或跨期符号失稳。

### 7.4 Model Increment

只有候选相对同人口Rank-Ridge在Rank IC和Top20上呈现预注册的跨期稳定正增量，才能标记
`NONLINEAR_MODEL_INCREMENT_PASS`。否则即使候选自身Rank IC为正，也只能说明人口/Feature存在信号，
不能证明复杂模型有增量。

## 8. 强制产物

每次正式评测至少生成并由manifest固定：

- `evaluation_summary.json`；
- `signal_metrics.parquet`或等价分段文件；
- `daily_metrics.csv`；
- `block_metrics.csv`；
- `decile_metrics.csv`；
- `tail_metrics.csv`；
- `rank_direction_metrics.csv`；
- 存在收益头时的`point_and_direction_metrics.csv`；
- `comparator_paired_bootstrap.csv`；
- `grouped_metrics.csv`和`score_exposure_metrics.csv`；
- `checkpoint_selection.csv`；
- `loss_curve.json`、`TRAIN_VALID_LOSS_CURVE.png`和分项曲线；
- Markdown训练/评测报告；
- 包含输入、checkpoint、预测、指标和图片SHA的`manifest.json`。

图形至少包括：

1. Train/Valid总Loss和分项Loss；
2. Rank IC、Top10、Top20随step曲线；
3. 各segment decile收益曲线；
4. 每日Rank IC/Top20时间图；
5. 候选与Rank-Ridge配对差；
6. 多模型研究时的score相关矩阵和Top20 overlap矩阵。

缺失任何强制产物、身份不一致、图表无法从机器文件复现，统一标记
`RANK_EVALUATION_ARTIFACTS_INCOMPLETE`。

## 9. Sanity Check

新数据链、Label、模型实现或重大Loss变更至少执行：

- 256–1024条固定样本、dropout关闭的小样本过拟合；
- 从不可变原始bar独立重算Label并做逐位/容差身份核验，RANSAC不替代身份检查；
- initialization-only与多seed shuffled-label null distribution；
- 完整signal DDP等价性、有限梯度和exact resume；
- score bucket先于outcome mask的future-conditioning检查。

Sanity PASS只能排除明显实现错误，不能替代泛化与模型增量门。

## 10. 禁止的解释

- 不得用整月百万行全局IC冒充日级横截面IC；
- 不得用raw score正负计算Rank ACC；
- 不得只报告winner lift而隐藏loser lift；
- 不得只报告ACC而隐藏多数类ACC、BAcc、MCC和coverage；
- 不得用Development挑checkpoint、Loss权重、band或Feature；
- 不得把不同PIT人口或不同Label的差异解释为纯模型增量；
- 不得因Rank IC为正就宣称收益点预测PASS；
- 不得因Top-tail失败就宣称模型完全没有宽排序信息；
- 不得在没有保存中间权重/预测时伪造历史checkpoint重选结果；
- 本标准不授权读取新数据、训练、refit、策略、回测、交易或远端推送。

机器可读合同见：
[rank_evaluation_contract_v1.json](../examples/cross_sectional_evaluation_standard/rank_evaluation_contract_v1.json)。
