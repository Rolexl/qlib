# 阶段性实验结果

## 可比性规则

- V5 与 V7 的 Pool、Label center 和 scaler 不同，只能比较整套 universe system。
- V7 与 V8A--D 共享同一物化人口、Feature、Label、scaler、backbone、seed、optimizer 和时间切分。
- V8A--D 只改变 objective；它们构成 Development study，不是四个独立 OOS 试验。
- Rank-Ridge 是 V8 同人口、同 target percentile 的线性增量门。

## V5：基础设施可信基线

| 时段 | Rank IC | Top20-Middle |
|---|---:|---:|
| January | 0.06071 | +3.11 bp |
| February | 0.04546 | -11.40 bp |
| March | 0.06940 | +5.37 bp |

V5 关闭完整人口、future mask、global pairwise、logical update、exact resume 和独立 verifier 问题；科学结论仍是
February tail FAIL。

## V7：只改变 PIT rule

| 时段 | PatchTST Rank IC | PatchTST Top20 | 同人口 Ridge Rank IC | 同人口 Ridge Top20 |
|---|---:|---:|---:|---:|
| January | 0.04635 | +0.07 bp | 0.04409 | +7.08 bp |
| February | 0.02514 | -5.26 bp | 0.05008 | +13.76 bp |
| March | 0.03449 | +4.56 bp | 0.01000 | -1.31 bp |

新 PIT 在 Ridge 下修复了 February tail，但 PatchTST 没有同人口稳定增量；PIT hypothesis 未通过三期门。

## V8A--V8D：只改变 objective

| 模型 | Objective | Jan IC / Top20 | Feb IC / Top20 | Mar IC / Top20 |
|---|---|---:|---:|---:|
| Rank-Ridge | target-percentile linear | 0.0628 / +2.07 bp | 0.0466 / +4.25 bp | 0.0379 / +4.97 bp |
| V8A | percentile Huber | 0.0570 / +8.10 bp | 0.0196 / -3.77 bp | 0.0130 / -3.62 bp |
| V8B | listwise CE | 0.0382 / +7.76 bp | 0.0320 / -6.11 bp | 0.0077 / +3.17 bp |
| V8C | Soft-Spearman | 0.0394 / -0.15 bp | 0.0188 / -0.53 bp | 0.0528 / +4.87 bp |
| V8D | LambdaRank NDCG@20% | 0.0330 / +5.93 bp | -0.0084 / -1.20 bp | 0.0142 / +5.75 bp |

统一评测结论：V8A--D 均为宽排序 `REAL_BUT_WEAK` 或 FAIL，Top-tail、收益点预测和相对 Ridge 非线性增量全部
FAIL。四个弱 return head 的 RMSE skill 均为负，prediction dispersion 仅为 target 的约 1.6%--12.6%。

## 阶段性结论

1. 当前数据中存在可迁移的低维线性宽截面信息。
2. 缩小 PIT universe 能改变 tail 条件分布，但没有让 PatchTST 稳定超过 Ridge。
3. Pointwise、listwise、SoftRank 和 LambdaRank 均未修复 February tail；不能再把问题归因于单一 Loss。
4. 下一轮若继续，主动变量应是真正新增的 PIT 信息或明确的时变状态；先做 Ridge 条件增量探针，不直接训练 V9。

