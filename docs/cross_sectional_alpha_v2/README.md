# Cross-sectional Alpha V2

V2只研究120分钟横截面排序。PIT 5%–15%、时间切分、17个逻辑Feature、lookback和PatchTST规模均与V1
保持一致；唯一实质变化是把全池相对收益拆成行业成分与个股行业残差，并在收益Huber之外加入同signal
time的Pairwise Ranking Loss。

行业分解不得收缩PIT人口：同截面同一行业至少5只时启用行业中位数；稀疏或未知行业回退为行业成分0、
个股残差等于原全池相对收益。min10候选因人口显著收缩已在训练前拒绝。

V1终止状态不会被修改。V2只读取2026-04-01之前数据；April及以后、共享多horizon、refit、策略、回测、
交易和远端推送均未授权。

正式训练身份为`run_v3`。训练loss在同一signal-time cell内计算Pairwise Ranking Loss；每250 step的
Valid Huber与全部排序指标仍覆盖完整固定Valid，Valid Pairwise则在DDP汇总完整截面后，以seed
`20260822`为每个signal time固定抽取4096对。这样既不受按股票分片的eval loader影响，也避免每次验证
枚举约千只股票的全部二次方pair。

`run_v2`在step 250发现Valid Pairwise因eval loader按股票分片而错误为0，已立即停止并永久禁止晋升。
