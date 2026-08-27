# Cross-sectional Alpha V8C SoftRank 120m

结论：`FAIL_V8C_SOFT_SPEARMAN_STOP_NO_APPROXIMATION_OR_WEIGHT_SEARCH_NO_APRIL`；best step `250`。

V8C 完整复用 V7 PIT20 5–10 mid80 人口、Feature、backbone、容量、seed、optimizer、步数与时间切分；唯一主动变化是在完整 observable list 上用 pairwise-sigmoid SoftRank 近似直接优化 Soft-Spearman。score 先按当前 signal 标准差归一化，近似温度固定为0.1、chunk 128，并保留0.1弱收益Huber；未搜索近似参数或增加模型参数。

## 冻结结果

| segment      |   Rank IC |   Top10-Middle |   Top20-Middle |   return RMSE skill vs Ridge |   return pred std / target std |   rank score std |   Top10 winner lift |   Top20 winner lift |
|:-------------|----------:|---------------:|---------------:|-----------------------------:|-------------------------------:|-----------------:|--------------------:|--------------------:|
| select_valid |  0.039460 |      -0.000485 |      -0.000015 |                    -0.007408 |                       0.100106 |         0.486227 |            0.641604 |            0.780190 |
| february     |  0.018783 |       0.000174 |      -0.000053 |                    -0.007645 |                       0.126296 |         0.606057 |            0.651892 |            0.779271 |
| march        |  0.052847 |      -0.000097 |       0.000487 |                    -0.003567 |                       0.096572 |         0.524191 |            0.542435 |            0.742954 |

排序使用 SoftRank score head；RMSE 使用独立 return head。排序增量主比较是同人口 Rank-Ridge；原 V7 return-Ridge 作为收益尺度与系统级上下文对照。April 及以后未读取；未执行近似常数/权重搜索、multi-horizon、refit、策略、回测、交易或远端推送。

![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)

![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
