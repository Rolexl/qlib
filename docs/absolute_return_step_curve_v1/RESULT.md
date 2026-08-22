# Absolute Return Direct V1 epoch 内过拟合诊断结果

结论：V1 不是“epoch 1 一开始就过拟合”，而是在 epoch 1 内先改善、约到 step 2000 达到当前共享 checkpoint 的最佳 March Valid，随后快速过拟合。原先只在 epoch 末评估，确实错过了更好的中间状态。

## 核心结果

| optimizer step | epoch 位置 | Train 累计 Huber | March Valid Huber | 相对最佳点 |
|---:|---:|---:|---:|---:|
| 100 | 2.3% | 0.560500 | 0.605990 | +1.22% |
| 500 | 11.3% | 0.472477 | 0.603106 | +0.74% |
| 1000 | 22.6% | 0.459697 | 0.601630 | +0.49% |
| 2000 | 45.3% | 0.451405 | **0.598685** | **最佳** |
| 3000 | 67.9% | 0.443346 | 0.605189 | +1.09% |
| 4416 | epoch 1 末 | 0.434255 | 0.629986 | +5.23% |
| 6000 | epoch 2 36% | 0.426606 | 0.650578 | +8.67% |
| 8832 | epoch 2 末 | 0.416748 | 0.662416 | +10.65% |

从 step 2000 到 8832，Train Huber 继续从 `0.451405` 降至 `0.416748`，但 Valid 从 `0.598685` 升至 `0.662416`，是明确的 Train–Valid 分叉，而不是“epoch 1 的 loss 还没收敛”。

## 各 horizon 的最佳 step

| horizon | 最佳 step | 最低 Valid Huber |
|---:|---:|---:|
| 5 | 500 | 0.595355 |
| 15 | 1000 | 0.626224 |
| 30 | 1000 | 0.644949 |
| 60 | 1000 | 0.632123 |
| 120 | 250 | 0.594568 |
| 240 | 2000 | 0.545577 |
| 480 | 2000 | 0.542857 |

短周期头通常在 step 500—1000 达到最低点，240/480 分钟头到 step 2000 才最好。equal-head 的共享 checkpoint 因此是不同 horizon 学习速度之间的折中；长周期头把共享最佳点推迟到 step 2000。

## 原因判断

1. 主要问题是一个 epoch 含 `4416` 个 optimizer steps，epoch 粒度太粗；不是必须先扩大模型或增加 epoch。
2. 短、长 horizon 的最佳训练进度不同，说明共享 backbone/共享训练节奏存在 head 间优化冲突。
3. epoch 1 末才验证会把 step 2000 之后约 2416 个已经有害的更新全部纳入 checkpoint。
4. 当前结果只证明训练动力学和 March Valid 选择问题，不能自动证明 step 2000 对新的时间段更好。

## 下一步建议

下一轮仍保持 V1 数据、特征、模型和 Huber 不变，只改训练控制：

- 将正式 checkpoint/完整 Valid 频率从每 epoch 改为每 250—500 steps；
- 将训练上限改为约 3000 steps，而不是按 2—6 epochs；
- 预注册固定候选网格，用 equal-head Valid Huber 选择共享 checkpoint；
- 同时保留各 horizon 曲线，若短长周期冲突在新时间块仍复现，再测试 horizon 分组或分阶段优化；
- 不用本次已观察过的 March Valid 反复调参并声称泛化提升，后续验证必须继续遵守时间顺序与数据边界。

## 身份与边界

- 运行：8× NVIDIA RTX PRO 5000 72GB，BF16，每卡 batch 256，global batch 2048。
- scheduler 仍按冻结 V1 的 6 epoch 总步数计算，只执行前 2 epoch。
- 10 次完整 March Valid；10 个诊断 checkpoint；总墙钟约 25.9 分钟。
- manifest：`artifacts/absolute_return_step_curve_v1/run_v1/_step_curve_manifest.json`。
- manifest SHA-256：`2875eb62b2307def30cc161c2feac26b3087333771bc54263c0005d3aeffcab7`。
- 未读取 April/May/June，未修改冻结 V1，未执行模型晋升、refit、策略、回测、交易或远端推送。
