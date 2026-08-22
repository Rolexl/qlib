# experiment: add absolute-return prediction diagnostics and feature rebuilds

## PR概述

本PR提交一条与横截面排序研究完全隔离的绝对收益预测路线，汇总并实现从直接绝对收益基准、训练与数据诊断、
市场共同收益与个股残差分解，到指数市场状态和双支路Feature重构的完整研究闭环。

研究目标是预测每只股票未来若干分钟的绝对毛收益，而不是直接优化同一时点的股票排序。Rank IC、AUC、ACC和
分位数组合收益只作为诊断指标；相对排序有效不等于绝对收益幅度或方向有效，也不能直接解释为交易信号。

本PR保留成功和失败证据。当前最重要的结论是：Label、PIT、优化器、模型拟合能力和稳定泄漏均未发现足以解释
失败的明显问题；指数能够很好地代表PIT池未来共同收益，但signal-time已知的现货、ETF和行业状态信息仍不能
稳定预测未来共同收益。个股残差模型存在横截面排序信息，但绝对残差幅度仍未胜过zero或Ridge。因此市场支路
和残差支路均未通过，未执行两支路重组，也不声称获得可用的绝对收益模型。

## 冻结研究问题

最终产品量保持为未来绝对毛收益：

```text
R_stock(t, h)
```

后续诊断将其拆成：

```text
R_stock(t, h)
= R_market(t, h)
+ R_residual(t, h)
```

其中：

- `R_market`为同一signal time合法PIT池未来收益的共同成分；
- `R_residual`为个股未来收益减去该共同成分；
- 两个支路分别训练、分别过门；
- 只有两个支路都通过预注册门禁后，才允许相加恢复绝对收益。

本轮两个支路均未通过，所以没有执行最终相加。

## 数据与时间安全协议

### PIT股票池

- 范围：沪深主板；
- 换手率字段：自由流通换手率；
- 计算方式：严格T-1、过去60个完整交易日算术平均；
- 最少有效观测：50个交易日；
- 主股票池区间：闭区间5%–15%；
- 股票池身份按交易日更新；
- 慢变量严格滞后一整个完整交易日；
- 分钟`t`的输入只允许使用`t`及以前可见的信息；
- 不采用随机时间切分。

### 最新市场与残差支路时间切分

| 用途 | 时间范围 |
|:--|:--|
| Train | 2025-07-01至2025-11-03 |
| Valid-select | 2025-11-03至2025-12-01 |
| Calibration | 2025-12-01至2026-01-05 |
| January Evaluation | 2026-01-05至2026-02-02 |

所有segment均独立执行label maturity检查，要求signal time和对应horizon的exit time同时位于该segment内。
旧的rolling-origin实验未执行split-local maturity，因此其模型数值已被明确标记为失效；原始指数源与分钟轴审计
仍可作为数据证据保留。

本次代码提交与测试没有触发新的市场数据读取。最新指数校准、市场Feature和残差Feature实验均未读取2026年4月
及以后数据；PR中保留的早期冻结回放报告仅作为历史证据，不授权重新读取保留期、refit、策略、回测、仓位、
订单或交易。

## 一、直接绝对收益基准与诊断闭环

基础模型使用共享PatchTST backbone和`5/15/30/60/120/240/480`分钟七个收益头。主要对照包括：

- zero prediction；
- Train mean和median；
- 5分钟momentum和reversal；
- Train-only streaming Ridge；
- RMSE skill、RMSE、MAE、ACC、BAcc、MCC、AUC；
- Pearson、Rank IC、分位数spread；
- 逐交易日指标和交易日block bootstrap。

依次进行的有界诊断包括：

| 实验 | 单变量改动 | 结论 |
|:--|:--|:--|
| `absolute_return_step_curve_v1` | step级验证和checkpoint | 更细checkpoint能找到较好训练点，但不能修复目标泛化 |
| `absolute_return_grouped_clocks_v1` | `5–60/120/240–480`分组训练时钟 | 修复不同horizon学习速度问题，但跨月绝对收益仍失败 |
| `absolute_return_pit_10_15_v1` | 股票池缩小到10%–15%换手率 | 未胜过同口径5%–15%人口 |
| `absolute_return_source_semantics_v2` | 修复状态与开盘集合竞价语义 | 指标近似持平，原始行情语义不是首要根因 |
| `absolute_return_mse_v1` | MSE替换Huber | RMSE略改善，但zero skill仍约为零或负，方向和排序退化 |
| `absolute_return_diagnostic_v1` | 每250 step逐头与分组日志 | 补齐诊断后仍未通过基线门 |

这些实验共同说明，继续调整epoch、checkpoint粒度、普通正则或同一OHLCVA信息的训练方式，缺乏足够证据。

## 二、Sanity Check

本路线完成了以下实现正确性检查：

1. 原始分钟Bar独立复算Label；
2. 固定小样本、关闭dropout后的过拟合测试；
3. shuffled-label多seed随机对照；
4. initialization-only配对；
5. 交易日moving-block bootstrap；
6. Train/Valid特征缺失率、median/IQR与标签比例漂移；
7. 日期、分钟位置、行业、换手率和市值分组；
8. 完整lookback内部位置缺失率；
9. 8卡checkpoint resume一致性。

关键结果：

- 原始Bar Label抽查105/105条float32 bit-exact，最大误差为0；
- 固定512条样本、dropout=0后，Huber由`0.585392`下降到`9.09e-05`，下降约99.98%；
- 首轮3-seed shuffled-label按严格逐seed规则为19/21通过；
- 后续10-seed initialization-only配对和交易日block bootstrap没有发现跨seed、跨日期块可重复的泄漏方向；
- 最终泄漏诊断为`PASS_NO_REPEATABLE_SHUFFLED_LABEL_LEAKAGE_PATTERN`。

这些结果只能排除明显实现错误和稳定泄漏，不能证明正式模型具有泛化能力。

## 三、市场共同收益与个股残差分解

`absolute_return_market_residual_v1`首次实现：

```text
Market common return + Stock residual = Absolute gross return
```

初版发现，为匹配股票loader，一个股票epoch内Market loader被重复permutation约1210次。随后
`absolute_return_market_residual_multirate_v1`引入独立训练时钟，修复Market数据过度循环，并改善中长周期误差。
但冻结时间外评测中，最终绝对收益仍未稳定胜过zero，个股残差排序也发生跨月翻转。

因此该实验只证明分解恒等式、数据对齐和独立训练时钟可实现，不证明两个分支已经可预测。

## 四、指数市场状态与Target对齐

### Target alignment诊断

使用未来五个宽基指数收益进行不可部署的事后对齐诊断：

| Horizon | 指数未来收益与PIT共同收益Pearson | RMSE skill | 结论 |
|--:|--:|--:|:--|
| 240m | 0.9181 | +49.67% | PASS |
| 480m | 0.9018 | +45.83% | PASS |

这证明五指数可以代表PIT池共同收益，排除了主要target/proxy mismatch；但未来指数收益不属于signal-time输入，
不能把该结果解释为可预测性。

### Signal-time指数模型

修复split-local maturity后，模型使用31项signal-time市场通道，训练240/480分钟收益头和上涨概率头：

```text
Loss = equal-head standardized Huber + 0.1 × BCE
```

| H | Raw Pearson | Raw RMSE skill | Calibrated RMSE skill | Probability AUC | Probability BAcc |
|--:|--:|--:|--:|--:|--:|
| 240m | +0.1461 | +0.088% | −2.771% | 66.27% | 50.00% |
| 480m | +0.1949 | +0.057% | −4.767% | 43.65% | 47.81% |

Valid-select、Calibration与January Evaluation之间的score→return映射发生翻转，两个horizon的交易日block
bootstrap下界也均未超过0。正式状态为：

```text
FAIL_INDEX_CALIBRATED_240_480_GATE
```

## 五、市场Feature重构

在相同target、时间切分、seed、PatchTST容量、优化器和门禁下，配对比较：

- `control31`：原31项PIT池和五指数市场输入；
- `etf46`：增加510050、510300、510500的15项简单分钟输入；
- `enhanced54`：再增加8项按有效行业去重后的行业状态中位数/IQR。

固定模型参数：

- 240/480分钟；
- 1200分钟lookback；
- patch length 30、stride 15；
- `d_model=32`、1层、2个attention heads、FFN 64；
- dropout 0.1；
- 8 GPU BF16、global batch 512；
- AdamW，学习率`3e-4`、weight decay `1e-2`；
- Loss为等权标准化Huber加`0.1 × BCE`；
- checkpoint只按固定Valid-select收益Huber选择。

January关键结果：

| Variant | H | Raw RMSE skill | Raw Pearson | Raw BAcc | Calibrated skill |
|:--|--:|--:|--:|--:|--:|
| control31 | 240 | +0.080% | 0.1436 | 49.73% | −2.77% |
| control31 | 480 | +0.050% | 0.1926 | 50.00% | −4.74% |
| etf46 | 240 | −0.28% | 0.0458 | 53.49% | −2.82% |
| etf46 | 480 | −0.22% | −0.0215 | 50.00% | −3.86% |
| enhanced54 | 240 | +0.25% | 0.1694 | 55.18% | −2.77% |
| enhanced54 | 480 | −4.73% | 0.2168 | 50.00% | −3.98% |

ETF-only没有改善配对控制组；ETF加行业状态只改善240分钟raw层面的局部状态/排序信息，480分钟幅度预测和
跨期Calibration仍失败。正式状态为：

```text
FAIL_MARKET_FEATURE_REBUILD_GATE
```

## 六、个股残差Feature重构

残差模型独立预测：

```text
个股未来绝对收益 − 同时点PIT池未来共同收益
```

输入包括：

- 12项个股/行业分钟特征；
- 5项严格T-1慢变量；
- 有效日期行业embedding；
- 54项signal-time市场条件序列；
- stock/market双PatchTST encoder后late fusion。

训练参数：

- Train `4,705,824`条；
- 完整Valid-select `1,310,112`条，固定选择样本`100,000`条；
- January Evaluation `1,034,064`条；
- 240/480分钟，1200分钟lookback；
- 模型参数`754,690`；
- 8 GPU BF16、global batch 512；
- AdamW学习率`3e-4`、weight decay `1e-2`；
- 等权标准化Huber；
- 最佳checkpoint为step 1500。

| H | RMSE skill vs no-info | Skill vs Ridge | BAcc | Pearson | Daily Rank IC |
|--:|--:|--:|--:|--:|--:|
| 240m | −0.648% | −0.280% | 50.79% | 0.0525 | 0.0789 |
| 480m | −0.887% | −0.511% | 49.99% | 0.0483 | 0.0780 |

残差模型学到了“同一时点哪些股票相对更强”的排序信息，但没有学到稳定的绝对残差幅度或双向方向。正式状态为：

```text
FAIL_RESIDUAL_GATE
```

由于市场支路也失败，本轮没有执行：

```text
market prediction + residual prediction
```

## 训练产物规则

正式训练生成但不全部进入Git的产物包括：

- `loss_curve.json`；
- 综合与逐horizon Train/Valid loss曲线；
- best/latest checkpoint；
- Train-only scaler；
- 完整预测与逐日/分组指标；
- baseline和bootstrap结果；
- 机器可读manifest及SHA-256边车。

本PR只提交实现、配置、合同、测试、报告和少量代表性曲线，不提交：

- 原始或派生市场数据；
- Qlib bin和Feature overlay；
- checkpoint与optimizer state；
- 完整预测；
- 大型CSV、Parquet、Numpy文件或artifact运行目录。

## 推荐代码阅读顺序

1. `docs/absolute_return/README.md`：路线与实验继承关系；
2. `docs/absolute_return/FEATURE_BRANCH_RESULT_20260822.md`：最新双支路合同和结果；
3. `absolute_return_direct_v1`与`absolute_return_continuous_v1`：基础Dataset、模型和诊断；
4. `absolute_return_index_target_alignment_v1`：target/proxy对齐；
5. `absolute_return_index_calibrated_240_480_v1`：修正maturity后的市场门；
6. `absolute_return_market_feature_rebuild_v1`：市场Feature配对实验；
7. `absolute_return_residual_feature_rebuild_v1`：个股残差实验。

## 测试与提交检查

执行：

```bash
.venv/bin/pytest -q \
  tests/absolute_return_direct_v1 \
  tests/absolute_return_continuous_v1 \
  tests/absolute_return_step_curve_v1 \
  tests/absolute_return_grouped_clocks_v1 \
  tests/absolute_return_market_residual_v1 \
  tests/absolute_return_market_residual_multirate_v1 \
  tests/absolute_return_market_state_v1 \
  tests/absolute_return_index_market_state_v1 \
  tests/absolute_return_index_target_alignment_v1 \
  tests/absolute_return_index_calibrated_240_480_v1 \
  tests/absolute_return_market_residual_feature_rebuild_v1
```

结果：

```text
146 passed, 1 warning in 25.96s
```

唯一warning来自Pandas对空或全NA DataFrame拼接行为的未来兼容提示，不影响当前测试结论。

## 综合结论

1. 当前失败不能简单归因于明显Label错误、模型无法优化或稳定数据泄漏；
2. checkpoint粒度、分组时钟、PIT缩池、source semantics与Huber/MSE均不是决定性根因；
3. 五个宽基指数未来收益能够很好地解释PIT池未来共同收益，target定义总体成立；
4. signal-time现货、ETF和行业状态只包含局部中长周期排序/状态信息，没有形成稳定的未来共同收益映射；
5. 个股残差模型存在约0.078的逐日横截面Rank IC，但绝对幅度和方向没有胜过简单基线；
6. 市场与残差两个支路均未通过，因此没有执行绝对收益重组；
7. 继续增加PatchTST层数、宽度、epoch或堆叠同源rolling feature缺乏证据；
8. 若继续绝对收益路线，应优先引入真正新增且PIT可审计的前瞻信息，例如股指期货基差/持仓、主动买卖资金流、
   逐笔成交或Level-2盘口；在缺少这些信息时应暂停绝对收益幅度研究。

## 版本结论汇总

| 阶段 | 主要问题 | 证据 | 正式结论 |
|:--|:--|:--|:--|
| 直接绝对收益 | PatchTST能否稳定胜简单基线 | 跨月RMSE skill与方向不稳定 | FAIL |
| 训练与数据诊断 | 是否为训练时长、PIT、数据语义或Loss问题 | 单变量对照均未修复 | FAIL |
| Target alignment | 指数是否能代表PIT共同收益 | 240/480m Pearson `0.918/0.902` | PASS_DIAGNOSTIC_ONLY |
| Signal-time指数预测 | 已知历史指数能否预测未来共同收益 | 校准skill `−2.77%/−4.77%` | FAIL |
| 市场Feature重构 | ETF和行业状态是否提供稳定增量 | 仅240m raw局部改善，480m失败 | FAIL |
| 个股残差Feature重构 | 是否能预测绝对残差 | RMSE skill为负，Rank IC约0.078 | FAIL |
| 双支路重组 | 是否恢复绝对收益 | 两支路均未过门 | NOT_RUN |

本PR的价值不是提交一个可投产模型，而是提供一条可复核的绝对收益研究实现和完整负结果证据链，明确已经排除
的方向、仍然存在的信息缺口，以及为什么当前不能把横截面排序能力误写成绝对收益预测成功。
