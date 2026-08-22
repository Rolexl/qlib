# V2 run_v2 Valid Pairwise基础设施拒绝记录

`run_v2`在step 250首次验证时，Train Pairwise为`0.73973`，但Valid Pairwise错误为`0.0`。原因是评估
DataLoader按股票跨rank/批次切分，局部batch中没有完整的同一signal-time横截面；这不是模型结果。

发现后已立即停止8卡进程。该运行的checkpoint、预测和曲线只保留作故障证据，不得恢复、比较或晋升。

修复后的正式身份是`run_v3`：先汇总完整Valid预测，再按固定seed为每个signal time抽取4096个满足
rank distance约束的pair；完整Valid Huber和排序指标保持不变。run_v3必须从step 0重新开始。
