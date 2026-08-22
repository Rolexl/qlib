# Cross-sectional Alpha V1 — 120m完整报告

结论：`FAIL_STAGE1_STOP_BEFORE_SHARED_MULTI_HORIZON`

模型并非没有横截面信号，但没有同时满足“跨月持续胜过Ridge、Top端持续为正、Top组绝对收益为正”。
因此保留120分钟最佳checkpoint与全部诊断，停止共享60/120/240训练。

## 实验合同

- 股票池：严格T-1、60交易日平均自由流通换手率、至少50个观测、闭区间5%–15%，每日刷新。
- Train：2025-07-01—2026-01-04；选模Valid：2026-01-05—2026-02-01。
- 冻结迁移：February 2026-02-02—2026-03-01；March 2026-03-02—2026-03-31。
- 目标：个股未来120分钟毛收益减同一signal time合法PIT池未来收益中位数。
- 输入：12个简单分钟动态特征、5个严格T-1慢变量和有效日期行业编码；lookback 480分钟。
- 模型：Tiny PatchTST，patch 30/stride 15、d_model 64、2层、4头，标准化Huber。
- 训练：8 GPU BF16，global batch上限1024，9898 step；每250 step完整Valid，按逐日等权Rank IC选模。
- 最佳checkpoint：step `7750`；未训练初始化不参与选模。

三项sanity check均通过：Label复算100/100逐位一致；固定512样本Huber由0.7613降至1.64e-5；
10-seed shuffled-label日Rank IC总体95%区间为`[-0.00726, 0.00911]`，无可重复泄漏方向。

## 冻结checkpoint完整指标

| 时段 | RMSE | MAE | ACC | BAcc | MCC | AUC | Pearson | 日Rank IC | block下界 | Top10−Middle | Top10绝对收益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.016412 | 0.010426 | 53.39% | 53.39% | 0.0704 | 55.05% | 0.08691 | 0.10741 | 0.09617 | 0.0404% | 0.0754% |
| January Valid | 0.019296 | 0.012576 | 53.08% | 53.08% | 0.0617 | 54.23% | 0.04598 | 0.08674 | 0.06297 | 0.0489% | 0.1835% |
| February | 0.016357 | 0.010515 | 52.32% | 52.33% | 0.0472 | 53.41% | 0.04923 | 0.06935 | 0.04011 | -0.0187% | 0.0922% |
| March | 0.017890 | 0.011693 | 53.29% | 53.29% | 0.0659 | 54.79% | 0.07388 | 0.08887 | 0.05152 | 0.1001% | -0.1385% |

ACC/AUC只作为辅助方向指标；本路线的主任务是同一时点股票间排序，不能用53%左右ACC单独否定或接受模型。

## 与同人口Ridge对照

| 时段 | PatchTST Rank IC | Ridge Rank IC | 增量 | PatchTST Top10−Middle | Ridge Top10−Middle | 判定 |
|---|---:|---:|---:|---:|---:|---|
| January | 0.08674 | 0.07775 | +0.00899 | 0.0489% | 0.0467% | 通过 |
| February | 0.06935 | 0.08264 | -0.01329 | -0.0187% | 0.0481% | 失败 |
| March | 0.08887 | 0.05835 | +0.03052 | 0.1001% | -0.0833% | 相对排序通过；绝对收益失败 |

## 解释

1. 横截面目标比此前绝对方向任务更接近可学习问题：Train、January、February、March的Rank IC均为正，
   且交易日block-bootstrap下界均大于0，没有出现整月排序符号翻转。
2. PatchTST确实提取了Ridge之外的信息，但增量不稳定：January和March更强，February反而弱于Ridge，且
   高分端相对中间组为负。
3. March的相对排序很好而Top10绝对收益为负并不矛盾：模型找到了“跌得更少/相对更强”的股票，但本路线
   不负责预测市场整体方向。后续若形成决策系统，应由另一条绝对收益或市场状态路线提供风险/卖点信息。
4. 这次失败不是明显实现错误、Label错误或单纯训练不足；继续增加层数、epoch或普通正则的优先级很低。

## 门禁与边界

失败项包括February未比Ridge至少高0.002、February Top10−Middle非正、March Top10绝对收益非正。
因此没有启动共享60/120/240模型，也没有读取April及以后数据，没有执行refit、策略、回测、交易或远端推送。

分组指标见`BEST_CHECKPOINT_GROUPED_METRICS.csv`；机器结果、预测、逐signal/逐日指标、best/latest checkpoint、
训练合同和哈希均保存在`artifacts/cross_sectional_alpha_v1/run_v1/stage1_120m/`。

![Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)

![120m独立Train/Valid loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
