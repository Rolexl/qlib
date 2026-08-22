# Absolute Return Market-Residual Multi-rate V1 Training and Stability Report

## 1. Executive conclusion

最终决策：`FAIL_MULTIRATE_STABILITY_GATE`。

独立训练时钟成功修复了旧 V2 的 Market 过度循环问题，但没有解决跨月状态翻转：

- Market 每个 Stock epoch 约 `1210.22` 次 permutation 已降为最多 `8` 次；
- March Market Huber 从旧 V2 的 `1.157540` 改善到 `0.786141`；
- 最终绝对收益 March/April RMSE 相对旧 V2 分别改善约 `10.48%/5.91%`；
- 但仍未击败 V1 step 2000，April 也未击败零预测；
- March 的强 residual 排序在 April 全面反转，行业中性后仍未恢复；
- 因此 Market loader 是真实缺陷，但不是 `MULTIFACTOR_INSTABILITY` 的根因。

该实验不晋升模型，不继续行业分支、分组 loss、新特征或联合 fine-tune。

## 2. Frozen design

- 数据、PIT pool、Feature、Label、七个 horizons、PatchTST 结构与 Huber 均保持 V2 不变；
- Market 阶段：唯一 timestamp loader，global batch `512`，固定 step `5/10/15/30/60/120`；
- Stock residual 阶段：Market encoder/heads 冻结，global batch `2048`，固定 step `250/500/750/1000/1500/2000/2500/3000`；
- 两阶段使用独立 optimizer/scheduler，不构造循环 Market loader；
- Stock 阶段未执行联合 fine-tune；65个 Market state tensors 与 Market checkpoint 逐位相同；
- 最终预测仍为 `market_prediction + alpha_prediction`，没有改成纯 Rank 目标。

## 3. Market stage

| step | completed permutations | March standardized Huber |
|---:|---:|---:|
| 5 | 0.33 | 0.821244 |
| 10 | 0.67 | 0.814526 |
| 15 | 1.00 | 0.787675 |
| 30 | 2.00 | 0.791594 |
| 60 | 4.00 | 0.786589 |
| 120 | 8.00 | **0.786141** |

选中 step `120`。没有根据结果扩展候选上限。

Market 的 March 核心 horizon Pearson 从旧 V2 的负值恢复：

| H | old V2 Pearson | multi-rate Pearson | old V2 RMSE | multi-rate RMSE |
|---:|---:|---:|---:|---:|
| 120 | -0.08851 | 0.08220 | 0.017975 | 0.012736 |
| 240 | -0.08439 | 0.21018 | 0.025398 | 0.019541 |
| 480 | -0.03793 | 0.31069 | 0.035634 | 0.028148 |

这证明旧 V2 的 Market 训练时钟确实存在实质问题。

## 4. Stock residual step curve

| step | equal-head raw RMSE | short 5—60 | 120 | long 240/480 |
|---:|---:|---:|---:|---:|
| 250 | 0.019539 | 0.009506 | 0.021853 | 0.038447 |
| 500 | 0.019547 | 0.009500 | 0.021856 | 0.038485 |
| 750 | **0.019474** | 0.009497 | 0.021821 | **0.038253** |
| 1000 | 0.019505 | 0.009503 | 0.021850 | 0.038335 |
| 1500 | 0.019500 | 0.009496 | **0.021809** | 0.038355 |
| 2000 | 0.019507 | 0.009493 | 0.021820 | 0.038379 |
| 2500 | 0.019500 | 0.009491 | 0.021806 | 0.038367 |
| 3000 | 0.019492 | **0.009491** | 0.021801 | 0.038339 |

共享 checkpoint 选中 step `750`。短周期仍缓慢改善，而长周期在 step 750 最好，进一步确认不同 horizon 的学习时钟不一致；本轮没有据此事后修改 loss。

## 5. Absolute-return RMSE

完整的逐 horizon 收益误差、方向混淆、上下行召回、Market 分量和横截面诊断已统一写入
[`EVALUATION_METRICS.md`](EVALUATION_METRICS.md)。以后该实验入口在 March/April 两份 evaluation 都完成时会自动重建这份汇总；
不再只在分散的 JSON 中保留指标。

| model | March macro RMSE | March zero skill | April macro RMSE | April zero skill |
|---|---:|---:|---:|---:|
| V1 step 2000 | **0.019366** | **+1.013%** | **0.016889** | -1.217% |
| old V2 epoch 1 | 0.021754 | -11.182% | 0.018039 | -8.108% |
| multi-rate | 0.019474 | +0.472% | 0.016973 | **-1.718%** |

Multi-rate 大幅修复旧 V2，但 March 仍比 V1 step 2000 差约 `0.56%`，April 差约 `0.50%`。April 对零预测也是负 skill，不能晋升。

方向 ACC 仅作诊断：七头 macro ACC 为 March `51.81%`、April `50.31%`；balanced ACC 为 March `51.26%`、April `47.94%`。

## 6. Cross-period stability

| period | H | raw Rank IC | sector-neutral Rank IC | raw spread | sector-neutral spread |
|---|---:|---:|---:|---:|---:|
| March | 120 | 0.08954 | 0.06056 | 0.004351 | 0.002930 |
| March | 240 | 0.11783 | 0.08010 | 0.008409 | 0.005499 |
| March | 480 | 0.11523 | 0.07050 | 0.011225 | 0.006479 |
| April | 120 | -0.05979 | -0.08629 | -0.005748 | -0.005477 |
| April | 240 | -0.14685 | -0.16035 | -0.017742 | -0.017189 |
| April | 480 | -0.28695 | -0.29543 | -0.047080 | -0.043607 |

March 排序看似非常强，但 April 三个 horizon 全部翻负，而且行业中性化没有恢复。该模型比旧 V2 更集中地学习了 March 有效、April 反向的低波动/低 MA20 bias 风格。

取证分类仍是 `MULTIFACTOR_INSTABILITY`：

- material feature-horizon rows：`99`；
- stable exposure + payoff flip：`61`；
- shifted exposure：`20`；
- 240/480m sector-neutral recovery：`false`。

代表暴露：`stock_realized_vol_1200` 的 March score exposure 在120/240/480m分别约 `-0.817/-0.810/-0.793`，April仍为 `-0.646/-0.625/-0.614`，但对应 future payoff 从 March 负值翻为 April 正值。

## 7. Decision and next boundary

本轮回答了两个问题：

1. `1210`轮 Market permutation 是否错误？**是。** 它导致了严重 Market 过拟合；独立时钟可明显修复。
2. 修复后共同收益+残差 estimand 是否获得稳定证据？**否。** 最终绝对收益未超过 V1，残差排序仍发生更强的 March→April 翻转。

因此按预注册停止条件：

- 不晋升 step 120/750 checkpoint；
- 不自动增加 Industry encoder；当前行业中性结果不支持它能恢复 April；
- 不测试更多 epoch、容量、常规正则或同源滚动 Feature；
- 后续若继续，只允许另立一个 factor-neutral residual / regime-conditioning 有界研究合同；
- 在该合同冻结前，不读取 May/June，不执行 refit、策略、回测或交易。

## 8. Integrity

- Market checkpoint SHA-256：`5c946300ff49430649a12b335027d04f57996596ff87aa193b4dd4382c2a8ad3`；
- Stock checkpoint SHA-256：`69ca4fcb5ac7ab16e89bf71f90124eaa52ccbeaeca0ed57b70f1560fb4dfa6fc`；
- March metrics SHA-256：`25cb607df09b01c4025a108eec290ee16df4a576b532e5582012214ac210b91b`；
- April metrics SHA-256：`cdefbd5c402089a648aaeb3ee280ec61c3babf95c2eb600b6302a44b25c505fb`；
- forensic summary SHA-256：`4f9bab444ac36b041967720d3fc6e01e08ff4d337358b0edaa346dfcbfbe1cb6`；
- March/April prediction reconstruction、target reconstruction和timestamp Market broadcast最大误差均为 `0`；
- March `1,226,880` stock rows / `1,008` timestamps；April `1,187,328` / `1,008`；
- May read=`false`；June read=`false`；joint fine-tune=`false`。
