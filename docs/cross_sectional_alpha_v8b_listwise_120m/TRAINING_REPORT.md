# Cross-sectional Alpha V8B Listwise 120m

结论：`FAIL_V8B_LISTWISE_STOP_NO_TEMPERATURE_OR_WEIGHT_SEARCH_NO_APRIL`；best step `1250`。

V8B 完整复用 V7 PIT20 5–10 mid80 人口、Feature、backbone、容量、seed、optimizer、步数与时间切分；唯一主动变化是完整 observable list 的 Listwise cross entropy。target/score temperature 均冻结为1.0，并保留0.1弱收益Huber；未增加参数。

## 冻结结果

| segment      |   Rank IC |   Top10-Middle |   Top20-Middle |   return RMSE skill vs Ridge |   return pred std / target std |   rank score std |   Top10 winner lift |   Top20 winner lift |
|:-------------|----------:|---------------:|---------------:|-----------------------------:|-------------------------------:|-----------------:|--------------------:|--------------------:|
| select_valid |  0.038323 |       0.000668 |       0.000776 |                    -0.003469 |                       0.019006 |         0.015772 |            0.736225 |            0.860944 |
| february     |  0.031882 |      -0.000838 |      -0.000611 |                    -0.002091 |                       0.023392 |         0.015491 |            0.559656 |            0.724981 |
| march        |  0.007680 |       0.000468 |       0.000317 |                    -0.001257 |                       0.018568 |         0.014835 |            0.619611 |            0.790727 |

排序使用 Listwise score head；RMSE 使用独立 return head。排序增量主比较是同人口 Rank-Ridge；原 V7 return-Ridge 作为收益尺度与系统级上下文对照。April 及以后未读取；未执行温度/权重搜索、multi-horizon、refit、策略、回测、交易或远端推送。

![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)

![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
