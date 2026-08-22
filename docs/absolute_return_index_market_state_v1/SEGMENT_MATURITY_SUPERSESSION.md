# Segment Maturity Supersession Notice

原 `absolute_return_index_market_state_v1` 的训练与评测结果不再作为有效的 rolling-origin 结论。

复核发现：旧 market dataset 虽按 segment 筛选 signal time，却直接使用全局 `market_target_valid`，没有再次要求每个 horizon 的 target `feature_ready_time` 严格早于该 segment 的结束时间。因此每段末尾最多有 47 个 240m 标签和 94 个 480m 标签跨越到下一时间段。

这不是原始行情、指数轴或未来特征泄漏；缺陷位于市场 target 的 split-local maturity mask。旧 checkpoint、曲线和报告保留为历史证据，不删除、不改写，但其数值不能再用于判断模型是否通过。

修正从 `absolute_return_index_target_alignment_v1` 开始生效，并在 `absolute_return_index_calibrated_240_480_v1` 的 Train、Valid-select、Calibration、Evaluation 四段分别 fail-closed 应用。后续实验不得复用旧 target scaler、checkpoint 或选择结论。
