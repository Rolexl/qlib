# 当前横截面系统合同

## 1. 数据与时间

- 外部分钟源只读；动态输入使用 source-semantics-v2。
- 研究信号 stride 为 5 个官方分钟，sequence lookback 为 480 个官方分钟。
- 只研究 120m horizon。
- Train：`[2025-07-01, 2026-01-05)`，按 target end-time purge。
- January：固定 checkpoint-selection Development。
- February/March：同一冻结 checkpoint 的 Development transfer。
- `2026-04-01` 为 fail-closed unread cutoff。

一个 segment 尾部 target 未成熟时整 signal purge。已经成熟的 signal 必须保留完整 PIT 人口并给全部成员打分；
未来 outcome observability 只能控制监督和收益计算，不能改变人口、score percentile 或 TopK 身份。

## 2. PIT 人口

每日使用截至 T-1 的最近 20 个交易所交易日，要求 20/20 个自由流通换手率值有效，不向更早日期回溯：

```text
turnover_mean_20 = mean(turnover[d], d in latest 20 exchange sessions ending T-1)
candidate        = 5% <= turnover_mean_20 <= 10%
final_pool       = candidate internal average-rank percentile in [0.1, 0.9]
```

股票池每日重算。所有 pool/industry Feature、pool-relative Label、行业分解、target percentile 和 Train scaler
都必须按该日 V7 Pool 重新因果计算。Population audit 得到最终池日均约 656.6 只、日间 retention 约 93.3%、
outcome coverage 约 95%；与 V5 Pool 的平均 Jaccard 约 0.35，因此 V5/V7 只能做整套 universe 比较。

## 3. Feature

12 个动态序列通道：

1. `stock_ret_1`：个股 1m 收益；
2. `stock_ret_5`：个股 5m 收益；
3. `stock_vwap_bias_20`：个股 20m VWAP 偏离；
4. `stock_high_low_range_20`：个股 20m 高低价振幅；
5. `stock_realized_vol_20`：个股 20m 实现波动；
6. `stock_volume_ratio_20`：个股 20m 成交量比；
7. `stock_amount_ratio_20`：个股 20m 成交额比；
8. `pool_ret_1_mean`：PIT 池 1m 平均收益；
9. `pool_positive_breadth_1`：PIT 池 1m 上涨宽度；
10. `sector_ret_5_median`：PIT 行业 5m 收益中位数；
11. `sector_positive_breadth_1`：PIT 行业 1m 上涨宽度；
12. `sector_amount_ratio_20_median`：PIT 行业 20m 成交额比中位数。

5 个严格 T-1 慢变量：`daily_ret_5`、`daily_ma20_bias`、`daily_vol_20`、`turnover_t1`、
`market_cap_log`。分类输入为 effective-dated PIT industry ID。

连续特征 scaler 只允许用 Train 拟合；缺失性通过 availability/data-missing/padding mask 显式表达，不允许未来填充。

## 4. Label 与人口顺序

原始研究价格结果使用 signal 后第 2 个官方分钟的 VWAP1 到第 122 个官方分钟的 VWAP1：

```text
stock_return = exit_vwap1 / entry_vwap1 - 1
pool_relative = stock_return - median(observed returns in frozen Pool_t)
industry_component = median(observed returns in frozen Industry_t) - pool_median
stock_residual = stock_return - industry_median
pool_relative = industry_component + stock_residual
```

行业可观察成员少于 5 时回退到 pool center；pool center 至少需要 100 个可观察 outcome。价格可观察的
limit-locked 行保留；真正缺失、停牌或企业行动 crossing 行不进入监督，但仍留在完整打分人口。

这是毛研究价格的相对收益，不是绝对收益、净收益或可成交收益。

## 5. PatchTST

- backbone：hierarchical Tiny PatchTST；
- lookback / patch length / patch stride：`480 / 30 / 15`；
- `d_model=64`，2 层 encoder，4 attention heads，dropout `0.1`；
- dynamic12 + slow5 + industry embedding；
- 参数量约 `160,050`；
- V5/V7 两头为 industry component 与 stock residual，最终 score 为两头相加；
- V8 将相同容量的两头重解释为 rank score 与弱 return head，不增加参数。

## 6. Loss

V5/V7：

```text
1.0 * final Huber
+ 0.5 * industry Huber
+ 0.5 * residual Huber
+ 0.2 * global pairwise logistic
```

Huber delta 为 1（Train-IQR 标准化空间）。Pairwise 只使用 outcome-observable 成员，真实 target percentile
距离至少 0.4，每个 signal 确定性最多 4,096 对，temperature 为 1。

V8 objective study：

- V8A：`1.0 * percentile Huber + 0.1 * return Huber`；
- V8B：`1.0 * listwise CE + 0.1 * return Huber`，target/score temperature 均为 1；
- V8C：`1.0 * Soft-Spearman + 0.1 * return Huber`，temperature 0.1、chunk 128；
- V8D：`1.0 * LambdaRank NDCG@20% + 0.1 * return Huber`，有方向 percentile relevance。

## 7. Ridge

- Return-Ridge 预测相同人口的 pool-relative return，用于 RMSE skill。
- Rank-Ridge 预测完整 signal target percentile，用于验证非线性/序列增量。
- Ridge 只使用 Train 拟合；alpha 从预注册 grid 中只用 January 选择，不读取 February/March 调参。
- 候选模型只有在相同人口、相同 Label 上稳定超过 Rank-Ridge，才能声称 PatchTST 增量。

## 8. 训练与 checkpoint

- seed `20260822`；8 GPU DDP；BF16；每 rank 8 workers；
- AdamW，peak LR `1e-4`，weight decay `0.01`；
- 5% linear warmup 后 cosine 到 0；gradient clip `1.0`；1 epoch；
- 一个完整 signal 对应一次 logical update；zero-supervision signal 完整前向但不更新 optimizer/scheduler；
- 每 250 supervised updates 对完整固定 January 评估；
- 必须保存 `loss_curve.json`、`TRAIN_VALID_LOSS_CURVE.png`、分项曲线与 exact-resume checkpoint。

历史 V5--V8 使用 Top20-first selector。未来实验应使用仓库 Stable-Rank selector：先满足宽 Rank IC 与跨时间块
稳定性，Top20 只作非负 guard，不再选择 January 单月 tail 峰值。历史 checkpoint 没有完整的 all-step 逐日预测与
权重，不能事后冒充完成 Stable-Rank 重选。

