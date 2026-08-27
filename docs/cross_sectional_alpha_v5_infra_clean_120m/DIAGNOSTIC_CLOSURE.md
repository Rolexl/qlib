# Cross-sectional Alpha V5 冻结诊断闭环

状态：`DIAGNOSTIC_CLOSURE_COMPLETE_FORMAL_V5_FAIL_UNCHANGED`。

本报告补齐冻结 best checkpoint 的事后诊断，不重新训练、不重新选 checkpoint、不读取 April，也不改变正式结论
`FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL`。正式训练报告及其 SHA 固定文件未修改。

## 结论

V5 的实现和监督链没有发现新的硬错误，但冻结的原始输出不是合格的 120m 收益幅度预测器：January、February、
March 相对各期最强 RMSE baseline 的 skill 分别为 `-0.6546% / -0.4334% / -0.1185%`，三期均为负。
这不等价于模型对收益数值完全没有信息；正 Rank IC 表明内部可能保留弱信息，只是原始输出的尺度和截距没有校准好。
方向诊断略高于随机，BAcc 为 `52.11% / 51.70% / 52.52%`，也不足以解释为稳定方向能力。

模型保留了宽截面排序能力，但 February 的 Top10/Top20 尾部仍为负。这与以下现象同时存在：预测标准差仅约为
target 标准差的 `4%—5%`，且预测上涨率从 January 的 `50.78%` 漂到 February/March 的
`62.39% / 61.11%`。前者是明显的输出尺度收缩，后者是 prediction intercept/calibration drift。
但同一 signal 内给所有 score 减去中位数并不会改变 Rank IC、Top10/Top20 身份或 spread，所以该截距漂移不能解释
February 的尾部反转。主要未解决问题仍是 tail conditional instability，不是“训练日志不足”本身。

最精确的总述是：V5 学到的是一个幅度极度收缩、跨月存在截距漂移的弱横截面 score；它对全截面排序有有限信息，
但既不能作为合格的 120m 原始数值收益预测器，也不能稳定把最高分股票转换成高收益尾部。

## 冻结 checkpoint 点指标

| 时段 | 观测行数 | RMSE | 最强 RMSE baseline | RMSE skill | ACC | BAcc | AUC | MCC | pred std | target std | pred上涨率 | target上涨率 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| January Valid | 957,255 | 0.022968 | Ridge | -0.6546% | 52.11% | 52.11% | 52.95% | 0.0421 | 0.001034 | 0.022828 | 50.78% | 49.95% |
| February | 670,973 | 0.019660 | Ridge | -0.4334% | 51.69% | 51.70% | 52.19% | 0.0352 | 0.000925 | 0.019585 | 62.39% | 49.95% |
| March | 1,165,568 | 0.020432 | Ridge | -0.1185% | 52.51% | 52.52% | 53.90% | 0.0517 | 0.001003 | 0.020401 | 61.11% | 49.97% |

V5 只有一个冻结的 `120m` horizon，因此原建议中的“至少 4/7 horizon 的 RMSE skill 为正”不能机械套用。按单
horizon 口径，三个已授权时期均未战胜 Ridge，结论仍是点预测无效。

这里的“无效”严格指 `raw/uncalibrated point forecast FAIL`，不能外推为“网络内部完全没有收益信息”。未来若重新授权
点预测诊断，可以只用 Train 拟合 `a + b × prediction` 并原样应用到后续月份，检验是否纯属尺度/截距校准问题；
这只能是新版本的事后诊断，不能追溯改变 V5 FAIL。

## 逐日与分组结果

- January / February / March 的逐日平均 BAcc 为 `52.00% / 51.70% / 52.51%`；日 Rank IC 为正的交易日数为
  `14/20 / 10/13 / 17/21`。逐日波动很大，单日 BAcc 最低分别为 `46.59% / 48.06% / 45.57%`。
- minute-slot 诊断显示明显状态差异：March 开盘早段多个槽位 BAcc 低于 50%，午后则普遍改善；这说明整月均值会
  掩盖日内异质性。
- 市值分组没有稳定单调关系。January 小中盘较好、February 大盘组较好、March 大盘组反而最弱，不能据此冻结
  一个静态市值过滤规则。
- 换手率分组也没有形成跨月稳定的优势带。这里分组的是 signal-time `turnover_t1`，不是决定 PIT 入池的历史均值；
  因此不能把该表解释成对 PIT 5%—15% 合同的重新选择。
- 行业组的正 BAcc 数分别为 `107/142 / 96/142 / 104/147`，正 within-industry Rank IC 数分别为
  `70/142 / 63/142 / 72/147`，行业间差异显著但没有单一行业解释整体结果。

February 的结构尤其关键：全截面 Rank IC 为正，但 Top10−Middle 和 Top20−Middle 分别为 `-15.88bp` 和
`-11.40bp`。这不是“整个 score 完全反向”，而是高分最右尾的条件收益关系塌陷或反转。BAcc、AUC 和 MCC 只能作为
弱排序信号的旁证，不能替代 tail spread 门。

详细逐日和分组表见：

- [daily_direction_metrics.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/daily_direction_metrics.csv)
- [minute_slot_metrics.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/minute_slot_metrics.csv)
- [industry_group_metrics.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/industry_group_metrics.csv)
- [turnover_bucket_metrics.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/turnover_bucket_metrics.csv)
- [market_cap_quintile_metrics.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/market_cap_quintile_metrics.csv)

## Train→January→February→March 数据漂移

目标分布使用每个时期的完整观测 Label，而不是抽样：

| 时段 | 总人口 | 可观测 Label | 覆盖率 | target mean | target std | 上涨率 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 7,276,152 | 6,874,262 | 94.48% | 0.001832 | 0.019528 | 49.97% |
| January | 1,007,304 | 957,255 | 95.03% | 0.002260 | 0.022828 | 49.95% |
| February | 707,328 | 670,973 | 94.86% | 0.001602 | 0.019585 | 49.95% |
| March | 1,226,880 | 1,165,568 | 95.00% | 0.001177 | 0.020401 | 49.97% |

相对收益 target 的中位数按构造为零，正负比例也会机械地接近 50/50。因此 `49.95%` 的稳定不能单独作为“Label
没有漂移”的强证据；它只能排除 V5 存在类似绝对收益任务的多数类比例变化。模型 prediction location 在
February/March 明显上移，但这是 calibration drift，不是类别先验变化，也不是尾部失败的原因。

特征审计对每个时期确定性抽取 `4,608` 条 sequence，覆盖全部合法 minute slot；每条 sequence 检查完整 `480m`
lookback。分布的最大绝对 median shift 约为 `0.16 / 0.29 / 0.28` 个 Train IQR，分别对应 January / February /
March，没有发现全局数量级突变。最大 usable-rate 变化在 January/February 为约 `18.52` 个百分点，主要来自
pool 聚合历史可用性；完整 lag 位置表保留了每个动态特征、每个 30m 历史桶的不可用率。

因此没有证据把 February 简化为“全部特征整体 OOD”。不过 usable-rate 的变化明显大于 median shift，而
missingness pattern 本身可以被序列模型利用；未来新模型必须保留 `Performance | FeatureAvailability` 诊断，当前
证据尚不足以把它认定为 V5 FAIL 的主因。

这是确定性、有 SHA 身份的有界抽样诊断，不冒充全人口全 lookback 穷举。完整 Label 分布仍使用全人口。

- [feature_distribution_by_period.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/feature_distribution_by_period.csv)
- [lookback_missingness_by_period_lag_bucket.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/lookback_missingness_by_period_lag_bucket.csv)
- [target_distribution_by_period.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/target_distribution_by_period.csv)

## Rank IC block-bootstrap 复核

原正式实现确实先在每个 signal time 计算 Rank IC，再按交易日求均值，最后对 ordered daily IC 做5交易日非循环
moving-block bootstrap；它不是误对百万行 observation 直接 bootstrap。

但 February 只有13个交易日。非循环5日块使中间日期被抽中的概率远高于边缘日期，最大 inclusion-probability 偏差
达到 `0.06069`；恰好 February 两个较大负值位于首尾附近。这使 bootstrap draw 均值从样本均值 `0.04546` 偏到
`0.06172`，原始单侧下界才会异常收紧到 `0.04400`。

| February 方法 | draw mean bias | 单侧95%下界 |
|---|---:|---:|
| IID day（block=1） | +0.00018 | 0.01357 |
| 非循环 block=3，原始 | +0.01261 | 0.03200 |
| 非循环 block=3，均值居中敏感性 | — | 0.01939 |
| 非循环 block=5，正式原始 | +0.01627 | 0.04400 |
| 非循环 block=5，均值居中敏感性 | — | 0.02774 |

因此正式 `0.04400` 下界不可解释为高精度置信界；小样本与边缘权重使它偏乐观。不过 IID day 和居中 block
敏感性下界仍为正，所以审计没有否定 February 的弱正 broad Rank IC，只降低了其置信强度。该修正不影响
February Top-tail 为负及 V5 正式 FAIL。

- [rank_ic_bootstrap_sensitivity.csv](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/rank_ic_bootstrap_sensitivity.csv)

## 三层 verdict

| 能力 | 判定 | 依据 |
|---|---|---|
| 原始收益幅度点预测 | `FAIL` | 三期 RMSE 全输 Ridge；输出 dispersion 仅为 target 的4%—5%；截距跨月漂移 |
| 宽截面排序 | `REAL_BUT_WEAK` | 三期 Rank IC、AUC、MCC 弱正，多数交易日日 IC 为正；bootstrap 置信度需降级解释 |
| Top-tail winner selection | `FAIL` | February Top10/Top20 spread 明确为负，最右尾关系不稳定 |

后续若获得真正新增的 PIT 信息，准入重点不应是 Rank IC 是否再增加几个千分点，而应直接检查 score decile 的
`E[target | score bucket]`，并把 D10 继续拆成 `90%—95% / 95%—97.5% / 97.5%—100%`。只有最右尾在多个
时间块保持正向，才值得进入新模型训练。

## 原建议完成度

| 建议 | V5 状态 |
|---|---|
| zero、Train mean/median、5m momentum/reversal、Ridge | 已完成 |
| RMSE skill、prediction/target 均值/标准差/分位数/上涨率 | 本闭环补齐 |
| 每日 IC、BAcc、MCC | 本闭环补齐 |
| 小样本过拟合 | PASS：512 rows、dropout=0，total loss `2.129309→0.037594` |
| Label 从 VWAP1 重算 | PASS：已做全人口精确重算，比随机约 100 条更强；RANSAC 不适合逐位身份核验 |
| shuffled-label + initialization-only | PASS：8 seeds，无同方向、同 horizon 可重复越界 |
| 每 250 step 分头 Train/Valid loss | 已存在于 `loss_curve.json` 和两张曲线图 |
| 日期、分钟、行业、换手率分组 | 冻结 best checkpoint 补齐；不在每 250 step 重算 |
| Train→January→February→March feature/Label 漂移 | 本闭环补齐 |
| 完整 lookback 历史位置缺失率 | 本闭环按 30m lag 桶补齐 |

历史训练没有保存每个中间 checkpoint 的完整预测，因此无法事后真实恢复每 250 step 的 prediction std、bias 和
up rate；不能用重跑或伪造填补。仓库训练规则已要求后续正式训练在每个 validation step 记录这些轻量统计，而昂贵
分组仍只对冻结 best checkpoint 执行一次。

## 身份与边界

- 冻结 checkpoint SHA-256：`03afb59159cfc50256d31f1180eae7947839b0322b794f352110bd916d18f308`。
- 正式 training manifest SHA-256：`0ae8e130235d6e083c491b745d59ee64693a021396a9b9773029801f41e5cba2`。
- 本闭环 manifest： [manifest.json](../../artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/frozen_best_diagnostic_closure/manifest.json)。
- 最新读取日期为 `2026-03-30`；April 及以后未读取。
- 未执行训练、checkpoint 选择、multi-horizon、refit、策略、回测、交易或远端推送。
