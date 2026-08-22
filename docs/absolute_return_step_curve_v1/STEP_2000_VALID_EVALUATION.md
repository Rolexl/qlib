# Absolute Return Direct V1 step 2000 推理评测结论

## 一句话结论

step 2000 明显优于原 epoch-1 checkpoint，但它主要改善了 120—480 分钟收益预测；5—60 分钟方向能力仍弱。整体 ACC 为 `55.44%`，低于同一人口多数类基线 `56.79%`，不能解释为已经具备可靠的全 horizon 涨跌预测能力。

March Valid 已参与 step 2000 的选择，因此以下均为选择集诊断，不是新的未见 Test 成绩。

## 总体指标

| 指标 | step 2000 | 解释 |
|---|---:|---|
| equal-head standardized Huber | 0.598685 | 当前 step 网格最佳 |
| 7-head 等权 raw RMSE | 0.01936603 | 不同 horizon 单位相同但尺度不同，仅作汇总 |
| 等权 zero-RMSE skill | +0.546% | 相对恒等于 0 的收益预测，小幅为正 |
| 等权 ACC | 55.437% | 低于多数类基线 |
| 等权多数类 ACC | 56.795% | 每个 horizon 永远预测多数方向 |
| ACC 超额 | -1.358 个百分点 | 裸 ACC 未战胜简单基线 |
| 等权 balanced ACC | 52.412% | 有少量双向判别信息，主要来自长 horizon |
| 等权 AUC | 52.693% | 连续收益分数的方向排序能力较弱 |
| 等权 Pearson | 0.09223 | 长 horizon 明显强于短 horizon |
| 等权 Rank IC | 0.04062 | 有一定截面排序信息，但不是本路线主目标 |

相对原 epoch-1 checkpoint，step 2000 的 7-head 等权 raw RMSE 下降 `0.00055324`，ACC 提升 `3.219` 个百分点。说明 step 级 checkpoint 确实修复了一部分 epoch 粒度选模损失，但没有解决根本的信息/目标问题。

## 逐 horizon 结果

| H | RMSE | Zero skill | ACC | Majority | BAcc | AUC | Pearson | Rank IC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.00404538 | -0.101% | 52.970% | 54.281% | 49.748% | 48.878% | -0.01207 | 0.02194 |
| 15 | 0.00760951 | -0.012% | 54.510% | 55.459% | 50.809% | 50.236% | 0.02534 | 0.02712 |
| 30 | 0.01095371 | +0.052% | 55.265% | 56.034% | 51.384% | 50.752% | 0.05066 | 0.02737 |
| 60 | 0.01539902 | +0.131% | 54.978% | 56.024% | 51.824% | 51.282% | 0.07874 | 0.03354 |
| 120 | 0.02180680 | +0.514% | 55.845% | 56.850% | 52.837% | 52.681% | 0.12643 | 0.04261 |
| 240 | 0.03096201 | +1.571% | 57.568% | 59.280% | 54.575% | 56.013% | 0.18408 | 0.06278 |
| 480 | 0.04478578 | +1.669% | 56.922% | 59.634% | 55.706% | 59.006% | 0.19241 | 0.06897 |

## 关键解释

1. **5 分钟头没有有效方向能力。** AUC `48.88%`、balanced ACC `49.75%`、Pearson 为负，RMSE 还略差于零预测。
2. **15—60 分钟只有很弱信号。** balanced ACC 约 `50.8%—51.8%`，尚不足以支持可靠方向判断。
3. **240/480 分钟头相对最好。** AUC 分别为 `56.01%/59.01%`，Pearson 为 `0.184/0.192`，zero-RMSE skill 约 `1.6%`；但裸 ACC 仍低于多数类基线。
4. **短周期预测存在明显“偏向下跌”。** 5/15/30 分钟预测上涨率仅 `12.38%/16.02%/17.67%`，导致下跌召回很高、上涨召回很低。裸 ACC 因类别不平衡看起来尚可，但不是双向能力。
5. **step-level early stopping 有价值但不是最终答案。** 它修复了 checkpoint 时机，却没有让短 horizon 获得足够信息。

## 建议

- 将 V1 后续训练控制固定为 step 粒度，不再仅在 epoch 末保存模型。
- 不应直接拿 step 2000 进入部署或声称“测试通过”；March Valid 已被用于选择。
- 若继续验证当前 V1，优先检查 240/480 分钟头在新的时间块是否保持优势。
- 5/15 分钟头若仍是主要产品目标，下一步重点应是输入信息和 horizon 结构，而不是增加训练 epoch。
- 可以预注册短周期组 `5/15/30/60` 与长周期组 `120/240/480` 的独立训练节奏或 checkpoint；在新的时间块验证之前，不根据本次结果事后晋升。

## 产物与边界

- 报告：`artifacts/absolute_return_step_curve_v1/run_v1/step_2000_valid_evaluation/VALID_EVALUATION_REPORT.md`
- 指标：`artifacts/absolute_return_step_curve_v1/run_v1/step_2000_valid_evaluation/valid_metrics.json`
- 行级预测：`artifacts/absolute_return_step_curve_v1/run_v1/step_2000_valid_evaluation/valid_predictions.parquet`
- 终态 manifest：`artifacts/absolute_return_step_curve_v1/run_v1/step_2000_valid_evaluation/_evaluation_manifest.json`
- 未读取 April/May/June；未执行模型晋升、refit、策略、回测、交易或远端推送。
