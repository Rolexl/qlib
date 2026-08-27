# Cross-sectional Alpha V7：PIT20 5%–10% mid80 实验合同

## 唯一外生变化

相对 V5 infrastructure-clean 120m，唯一主动修改的设计变量是每日 PIT membership：使用 T-1 结束的固定最近 20 个交易所交易日，要求 20/20 个换手率值有效，不向更早日期回溯；先保留 20 日平均自由流通换手率 `[5%,10%]`，再按候选池内 average-rank percentile 保留 `[0.1,0.9]`。

Pool 改变后，pool feature、pool-relative Label、行业分解、pairwise percentile 和 Train scaler 都必须按新 Pool 从头因果计算。Feature 公式、模型、Loss、seed、optimizer、学习率、训练步数与时间切分不变。

## Feature

480 个官方分钟 lookback，共 12 个动态特征：

- 个股：1/5 分钟收益、20 分钟 VWAP 偏离、20 分钟高低价振幅、20 分钟实现波动率、20 分钟成交量比、20 分钟成交额比；
- 新 PIT 池：全池 1 分钟平均收益、上涨宽度；
- PIT 行业：5 分钟收益中位数、上涨宽度、20 分钟成交额比中位数。

另有 5 个严格 T-1 慢特征：5 日收益、MA20 偏离、20 日波动率、T-1 换手率、总市值对数；行业使用 effective-dated PIT 行业 ID。没有新增 Feature，也没有使用 V6 tail Feature 或新模型头。

## Label 与 Loss

120m 原始研究价格收益为：signal 后第 2 个官方分钟的 VWAP1 到第 122 个官方分钟的 VWAP1 收益。先冻结完整 signal-time Pool；未来 outcome observable 只决定哪些成员有真实收益，不得重定义 Pool 或 TopK。

最终目标：

`stock return - same-signal observed-pool median`。

行业分量与个股残差满足精确相加：

`(industry median - pool median) + (stock return - industry median) = pool-relative return`。

Loss 完全继承 V5：

`1.0 × final Huber + 0.5 × industry Huber + 0.5 × residual Huber + 0.2 × global pairwise`。

Huber delta 为 1（Train-IQR 标准化空间）；pairwise 在完整 signal-time 内构造，只用 outcome-observable 样本，真实 target percentile 距离至少 0.4，每个 signal 固定、确定性最多 4,096 对，temperature 1。一个完整 signal 对应一次 logical update；无监督 signal 只完整前向，不更新 optimizer/scheduler。

## 时间与选择

- Train：`[2025-07-01, 2026-01-05)`，并按 target end-time purge；
- January：固定完整 Valid，只用于 checkpoint 选择；
- February / March：冻结 checkpoint 的 Development transfer；
- April 及以后：禁止读取。

模型为 Tiny PatchTST：lookback 480、patch 30、stride 15、d_model 64、2 层、4 heads、dropout 0.1；8 GPU BF16，AdamW，peak LR `1e-4`，weight decay `0.01`，5% warmup + cosine，seed `20260822`，1 epoch，每 250 个 supervised updates 做一次完整 January Valid。

每次验证必须记录逐分量 Train/Valid loss；正式训练必须生成 `loss_curve.json`、`TRAIN_VALID_LOSS_CURVE.png` 和 `PER_HEAD_TRAIN_VALID_LOSS_CURVES.png`，best checkpoint 只按 January `Top20−Middle`（约束 Rank IC > 0，Top10 tie-break）选择。

## 冻结门

- Population：规模、coverage、行业/市值集中度不得异常恶化；
- Alpha：January/February/March 的 Rank IC 与 Top20−Middle 均保持正方向，February 必须由 V5 的负 tail 修复为正；
- Model increment：V7 PatchTST 相对 V7 同人口 Ridge 必须跨期稳定增量；
- V7 与 V5 仅解释为整套 universe 系统差异，不能称为同人口模型增量；
- 若 February tail 仍负或 PatchTST 没有稳定 Ridge 增量，停止该 PIT 路线，不扫描窗口、换手率区间或 mid-band。
