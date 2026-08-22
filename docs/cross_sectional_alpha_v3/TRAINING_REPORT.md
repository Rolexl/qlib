# Cross-sectional Alpha V3：OHLCVA特征重构与120分钟训练报告

## 结论

正式结论为 `FAIL_V3_120M_NO_INCREMENTAL_PROMOTION_NO_APRIL`，最佳checkpoint为step `7750`。

V3在January、February、March的宽截面Rank IC都略高于V2，但没有修复核心问题：February的
Top10−Middle与Top20−Middle仍为负。因此，这8项特征包含少量增量排序信息，却没有让极端高分端获得
跨月稳定性；不能晋升，也不应据此继续多horizon训练。

## 实验边界

- 股票池：严格沿用V2的沪深主板、T-1 60日平均换手率5%–15% PIT人口；未增删任何样本。
- 目标：120分钟股票收益减同signal time股票池收益中位数。
- Train：`2025-07-01`至`2026-01-05`，6,666,739条。
- checkpoint选择Valid：`2026-01-05`至`2026-02-02`，914,119条。
- 时间迁移：February 644,789条、March 1,131,334条，使用同一个冻结checkpoint。
- April及以后未读取；未执行多horizon、refit、策略、回测、交易或远端推送。

先前的冻结单变量/条件探针未通过严格预训练门；随后用户明确授权仍按同参数训练一组，用于检验这些特征在
完整时序表示中的联合增量。该授权不改变探针历史结论，也不允许用训练结果事后重写探针门。

## 特征构造

V3保留V2的12项分钟特征、5项严格T-1慢变量和PIT行业编码，只新增以下8项因果分钟序列特征，动态
通道从12增至20：

| 新特征 | 中文含义 | 构造口径 |
|:--|:--|:--|
| `stock_minus_industry_return_20` | 20分钟个股减行业收益 | 个股20分钟收益减同signal、同行业PIT合法股票中位数 |
| `stock_minus_pool_return_60` | 60分钟个股减股票池收益 | 个股60分钟收益减同signal PIT合法股票中位数 |
| `amount_20_industry_percentile` | 20分钟成交额行业内百分位 | 同signal、同行业截面百分位 |
| `same_minute_t1_abnormal_amount` | 同分钟位置异常成交额 | 当前`log1p(amount)`相对严格前20个完整交易日同分钟median/IQR |
| `signed_trend_consistency_20` | 20分钟有符号趋势一致性 | `sign(log价格路径斜率) × R²` |
| `upside_downside_realized_vol_log_ratio_20` | 上下行波动不对称 | 上行/下行实现半方差的稳健对数比 |
| `price_impact_proxy_20` | 20分钟价格冲击代理 | `abs(20分钟收益) / max(20分钟额比, 0.1)` |
| `jump_concentration_20` | 20分钟跳跃集中度 | 最大单分钟绝对收益除以窗口实现波动 |

所有特征在分钟`t`只使用`t`及以前的bar；横截面中心只由当前PIT成员和signal合法性确定，不读取Label
有效性或未来收益。没有资金流、`buy_amount`、逐笔、盘口或外部板块指数时，没有用OHLCVA伪装这些信息。

Train样本端点可用率为78.69%–93.84%，完整lookback去重分钟位置可用率为74.97%–91.32%；缺失通过
显式availability/missing mask进入模型，没有未来填充。物化张量约3.8 GiB。

## 模型、Loss与训练参数

- Backbone：与V2相同的Tiny PatchTST；lookback 480分钟，patch 30、stride 15，`d_model=64`，
  2层、4头、dropout 0.1。
- 输出：行业共同成分头与个股行业残差头，最终分数为两头相加。
- Loss：最终收益Huber `1.0` + 行业头Huber `0.5` + 残差头Huber `0.5` + 同signal pairwise logistic `0.2`。
- 固定seed：`20260822`；8卡BF16；每卡batch 128，全局batch 1024；每卡8个DataLoader worker。
- 优化：AdamW，峰值学习率`1e-4`，5%线性warmup后cosine降至0，weight decay 0.01，gradient clip 1.0。
- 一epoch共9,898 optimizer steps；每250步对完整914,119条January Valid评估并保存best/latest。
- selector：在Top20−Middle为正的checkpoint中最大化每日Rank IC；若无合格点才退回最大Rank IC。

512条固定样本、关闭dropout的小样本过拟合在step 1100通过；8卡runtime profile达到约11,348样本/秒，
峰值显存约689 MiB/卡，checkpoint resume逐值一致。正式训练加全部验证和终评耗时约1,634秒。

## V3、V2与Ridge对照

| 时间段 | V3 Rank IC | V2 Rank IC | Ridge Rank IC | V3−V2 | Rank IC 95%下界 | Top10−Middle | Top20−Middle |
|:--|--:|--:|--:|--:|--:|--:|--:|
| January Valid | 0.088969 | 0.087235 | 0.077750 | +0.001734 | 0.067023 | +0.000390 | +0.000303 |
| February | 0.072678 | 0.068239 | 0.082638 | +0.004438 | 0.045002 | **−0.000185** | **−0.000051** |
| March | 0.094634 | 0.093104 | 0.058353 | +0.001530 | 0.058151 | +0.001069 | +0.000953 |

三段Rank IC及其日期块置信下界均为正，说明模型具有宽截面排序能力；但February高分端仍比中部更差，
且February Rank IC仍低于Ridge约0.00996。新增特征没有通过预注册tail稳定性门。

## 点预测与方向诊断

| 时间段 | RMSE | ACC | BAcc | AUC | MCC |
|:--|--:|--:|--:|--:|--:|
| Train | 0.016416 | 53.47% | 53.48% | 55.23% | 0.0721 |
| January Valid | 0.019305 | 53.18% | 53.18% | 54.36% | 0.0636 |
| February | 0.016355 | 52.49% | 52.49% | 53.61% | 0.0509 |
| March | 0.017888 | 53.51% | 53.51% | 55.22% | 0.0706 |

这些方向指标只是诊断，不是本路线的选择目标。March的相对Top10−Middle为正，但Top10绝对收益均值为
−0.001294，进一步说明“横截面选得相对更好”不等于“预测绝对上涨”。

## 训练曲线

Valid composite loss在前500步迅速下降，此后约稳定在1.102–1.105；Rank IC继续缓慢上升并在step 7750
达到selector最优。没有出现晚期loss崩塌，但存在明显的早期平台期；继续增加epoch不解决February tail问题。

![Train/Valid综合Loss](TRAIN_VALID_LOSS_CURVE.png)

![分头Train/Valid Huber](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)

## 产物与审计

- 正式manifest：`artifacts/cross_sectional_alpha_v3/run_v1/training_120m/manifest.json`
- 完成验证：`artifacts/cross_sectional_alpha_v3/run_v1/training_120m/verification_manifest.json`
- best/latest checkpoint、完整预测、每日/每signal指标、分组指标和step级曲线均已落盘。
- 独立验证结论：`PASS_V3_FEATURE_TRAINING_AND_EVALUATION_VERIFICATION`。

当前合理结论是：OHLCVA重构带来了小幅、跨三段一致的宽截面Rank IC增量，但没有解决Top-tail的跨期
不稳定性。不要继续堆叠同源滚动特征或调PatchTST容量；若继续该路线，应等待真正新增的PIT信息源。
