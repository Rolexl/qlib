# 已知限制与未解决问题

## 已关闭的实现问题

- future outcome validity 反向定义模型人口；
- 先删 outcome-unobservable 股票再计算 TopK；
- DDP 局部 target percentile 与完整 signal percentile 不一致；
- 不同 signal 大小产生隐式训练权重；
- zero-supervision signal 静默丢弃；
- Train/Select target end-time 未 purge；
- 行业码层级映射错误；
- 非 Train-only scaler 风险；
- checkpoint 无法 exact resume；
- verifier 写死或预知结论；
- 缺少 step 级完整固定 Valid 与训练曲线；
- 缺少同人口 Ridge 和统一 Rank 评测。

## 尚未关闭的科学问题

1. PatchTST 在 January/February/March 没有稳定超过同人口 Rank-Ridge。
2. January 选中的高分 tail 在 February 反转，Top20 conditional relation 不稳定。
3. Return head 的 raw RMSE skill 为负且输出尺度显著收缩。
4. 当前 OHLCVA 更容易表示 activity/magnitude，稳定 signed direction 信息不足。
5. V7 Pool 与 V5 Pool Jaccard 约 0.35；universe 改变不能解释成同人口模型改进。
6. February 只有较少交易日，任何 block bootstrap 下界都必须做小样本敏感性解释。
7. January/February/March 已用于多轮 Development 决策；只有 April 或更新封存数据才能提供新 OOS 证据。

## 代码组织债务

- V5 backbone 已完成自包含迁移，并通过一次性逐值、逐输入梯度、逐参数梯度零差异检查；不再依赖历史版本。
- V5 execution 同时承担训练循环、DDP、指标、作图和 checkpoint，文件偏大。
- V8A--D 的训练入口存在重复 orchestration；objective 应最终改为注册式接口。
- 历史 frozen manifest 固定旧文件路径与 SHA，不能通过移动文件“美化”后仍宣称原实验可复现。

未来可继续拆分 V5 execution 和统一 V8 objective 注册接口，但这不影响从 V5 开始完整阅读和运行当前路线。
