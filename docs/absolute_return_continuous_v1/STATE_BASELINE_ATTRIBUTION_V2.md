# Courage Strict Continuous V1 市场共同收益归因上限

## 结论

- 机器判定：`COMMON_BASELINE_ERROR_PRESENT_CAUSAL_STATE_ESTIMATOR_FAIL`。
- 六状态因果估计器判定仍为：`DO_NOT_SUPPORT_STATE_BASELINE_HYPOTHESIS`。
- Oracle把每个时点真实横截面平均未来收益加回模型横截面残差；它使用未来Label，只能做归因上限，不能用于训练、选模或部署。

| Period | Oracle skill vs raw | Positive horizons | Gate |
|:--|---:|---:|:--|
| january | +6.943% | 7/7 | PASS |
| february | +5.807% | 7/7 | PASS |
| march | +16.755% | 7/7 | PASS |

## 解释

- Oracle通过而因果六状态失败：共同市场收益误差确实存在，但现有状态变量和20日历史均值无法提前预测它；不能据此训练当前六状态标准化模型。
- Oracle也失败：共同市场基准不是主要瓶颈，应转向个股残差本身或新增信息源。
- 只有因果状态门通过，才有理由另行设计状态标准化训练合同；本实验固定不授权训练。

未读取2026-04-01及以后数据；未执行训练、refit、策略、回测、交易或远端推送。
