# Cross-sectional Alpha V8D LambdaRank 120m

结论：`FAIL_V8D_LAMBDARANK_NDCG20_STOP_NO_SEMANTIC_OR_WEIGHT_SEARCH_NO_APRIL`；best step `250`。

V8D 完整复用 V7 PIT20 5–10 mid80 人口、Feature、backbone、容量、seed、optimizer、步数与时间切分；唯一主动变化是完整 observable list 的 LambdaRank NDCG@20% objective。relevance 是有符号方向的 target percentile，gain=`2^q-1`，discount=`1/log2(position+2)` 并在 Top20% 截断，score temperature=1.0，不抽样 pair，并保留0.1弱收益Huber；未增加参数。

## 冻结结果

| segment      |   Rank IC |   Top10-Middle |   Top20-Middle |   return RMSE skill vs Ridge |   return pred std / target std |   rank score std |   Top10 winner lift |   Top20 winner lift |
|:-------------|----------:|---------------:|---------------:|-----------------------------:|-------------------------------:|-----------------:|--------------------:|--------------------:|
| select_valid |  0.032954 |       0.000824 |       0.000593 |                    -0.002080 |                       0.042930 |         0.036329 |            0.973212 |            0.972180 |
| february     | -0.008349 |       0.000213 |      -0.000120 |                    -0.001082 |                       0.042935 |         0.038637 |            0.942981 |            0.927181 |
| march        |  0.014289 |       0.000511 |       0.000575 |                    -0.000140 |                       0.038862 |         0.041402 |            0.883090 |            0.990724 |

排序使用 LambdaRank score head；RMSE 使用独立 return head。排序增量主比较是同人口 Rank-Ridge；原 V7 return-Ridge 作为收益尺度与系统级上下文对照。April 及以后未读取；未执行 relevance/gain/discount/权重搜索、multi-horizon、refit、策略、回测、交易或远端推送。

![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)

![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
