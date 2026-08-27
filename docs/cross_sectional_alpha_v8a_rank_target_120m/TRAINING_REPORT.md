# Cross-sectional Alpha V8A Rank Target 120m

结论：`FAIL_V8A_RANK_TARGET_STOP_NO_WEIGHT_SEARCH_NO_APRIL`；best step `2250`。

V8A 完整复用 V7 PIT20 5–10 mid80 人口、Feature、backbone、容量、seed、optimizer、步数与时间切分；唯一主动变化为 Rank Target Regression objective。既有两个输出头分别预测 target percentile 与弱监督标准化收益，未增加参数。

## 冻结结果

| segment      |   Rank IC |   Top10-Middle |   Top20-Middle |   return RMSE skill vs Ridge |   return pred std / target std |   rank score std |   Top10 winner lift |   Top20 winner lift |
|:-------------|----------:|---------------:|---------------:|-----------------------------:|-------------------------------:|-----------------:|--------------------:|--------------------:|
| select_valid |  0.056960 |       0.000556 |       0.000810 |                    -0.002509 |                       0.016175 |         0.010236 |            0.833342 |            0.947503 |
| february     |  0.019578 |      -0.000435 |      -0.000377 |                    -0.001287 |                       0.018611 |         0.009140 |            0.597132 |            0.758689 |
| march        |  0.012997 |      -0.000584 |      -0.000362 |                    -0.000623 |                       0.016567 |         0.009401 |            0.687691 |            0.853058 |

换算为基点后，January 的 Top10/Top20−Middle 为 `+5.56/+8.10 bp`，但 February 为
`−4.35/−3.77 bp`，March 为 `−5.84/−3.62 bp`。因此 V8A 只在 checkpoint-selection 月形成了
较强 tail，未迁移到后续两个 Development 月。

## 同目标 Rank-Ridge 对照

| 时段 | V8A Rank IC | Rank-Ridge Rank IC | V8A Top20 | Rank-Ridge Top20 | V8A−Rank-Ridge Top20 |
|---|---:|---:|---:|---:|---:|
| January | 0.056960 | 0.062994 | +8.10 bp | +2.07 bp | +6.03 bp |
| February | 0.019578 | 0.046547 | −3.77 bp | +4.25 bp | −8.03 bp |
| March | 0.012997 | 0.037921 | −3.62 bp | +4.97 bp | −8.60 bp |

January 的 Top20 增量单侧 5 日块下界为正，但 February/March 的平均增量均为负，且 February
两侧区间不跨零。`same_population_rank_target_ridge_increment_gate_pass = false`。

## 训练曲线解释

- 共执行 `5,873` 个 supervised updates，约 `21.6` 分钟；每 250 steps 对完整固定 January 验证。
- step 2250 达到最高 January Top20；step 2500 以后 Rank IC 仍约为正，但 Top20 多数转负并持续到终点。
- 这说明 pointwise percentile Huber 能学习宽排序，却没有让 tail payoff 随训练稳定改善。
- return head 的 prediction std 仅为 target std 的 `1.6%–1.9%`，三期 RMSE skill 均为负；弱 return 辅助头也未成为有效点预测器。

正式失败原因不是训练中断、曲线缺失或没有 selectable checkpoint，而是冻结 best 的跨期 tail 与同目标线性增量门失败。

排序使用 rank head；RMSE 使用独立 return head。排序增量主比较是同人口、同 target-percentile objective 的 Rank-Ridge；原 V7 return-Ridge 作为收益尺度与系统级上下文对照。April 及以后未读取；未执行 multi-horizon、Loss 权重搜索、refit、策略、回测、交易或远端推送。

![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)

![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
