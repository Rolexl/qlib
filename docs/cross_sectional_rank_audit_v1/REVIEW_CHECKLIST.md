# 代码审计清单

## 数据与 PIT

- [ ] 交易日轴、官方分钟轴、午休与尾盘 slot 无 off-by-one。
- [ ] PIT20 窗口严格为 T-1 截止的最近 20 个交易所交易日，20/20 有效且不回溯补齐。
- [ ] `[5%,10%]` 与 candidate 内 P10--P90 的边界、并列值和 average-rank 语义明确。
- [ ] 基础资格、行业身份、上市/停牌/企业行动状态均为 signal-time 可知。
- [ ] support dates 只服务 lookback，不进入训练/Label 人口。

## Feature 与 scaler

- [ ] 12 个动态 Feature 在分钟 t 只使用 t 及以前数据。
- [ ] pool/industry 横截面只使用冻结 Pool_t，不使用 future outcome mask。
- [ ] slow5 严格 T-1；industry 为 effective-dated。
- [ ] scaler 只用 Train；clip、median/IQR 与 missing mask 在 Train/Valid 完全一致。
- [ ] 完整 480m lookback 的缺失、padding 与 availability 不混淆。

## Label 与人口

- [ ] entry/exit VWAP1 对应 `+2/+122` 官方分钟且 120m 语义正确。
- [ ] corporate-action crossing、停牌、真正缺失与 limit-locked 分类正确。
- [ ] 完整人口先打分，TopK 后应用 outcome mask。
- [ ] observed pool/industry median 只影响 Label，不反向改变 Pool_t。
- [ ] Train 最晚 label end-time 严格早于 January 首个 signal。

## 模型、Loss 与 DDP

- [ ] patch 切分、padding/mask、slow encoder 与行业 embedding 维度正确。
- [ ] 一个完整 signal 恰好一次 logical update。
- [ ] global gather 保持梯度且 pair normalization 不随 world size 改变。
- [ ] V5/V7 四项 Loss 与 V8A--D objective 的 target、符号和归一化匹配合同。
- [ ] zero-supervision signal 不更新 optimizer/scheduler。
- [ ] fresh/resume 的模型、optimizer、scheduler、sampler 与 RNG 状态等价。

## Ridge 与评测

- [ ] Ridge 与 PatchTST 使用同人口、同 target 身份和合法 Feature 信息。
- [ ] alpha 只用 January 选择，February/March 不参与调参。
- [ ] signal 内指标 -> 交易日等权 -> segment 的聚合顺序正确。
- [ ] Rank IC、TopK、winner/loser lift 的并列值与 coverage 处理明确。
- [ ] 5 日 bootstrap 对短月份报告 IID/居中/循环等敏感性，不夸大置信度。
- [ ] Rank方向与 raw return方向指标分表、分名。

## 结论边界

- [ ] January/February/March 明确标为 Development。
- [ ] April 及以后 fail-closed 未读。
- [ ] V5/V7 不宣称同人口模型增量。
- [ ] V8A--D 不从多版本中事后挑最好者冒充测试结果。
- [ ] 研究价格收益不表述为可成交、扣费后或策略收益。

