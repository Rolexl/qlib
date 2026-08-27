# V1--V4 历史压缩说明

V1--V4 不进入当前模型比较，只解释为什么 V5 必须存在：

| 版本 | 唯一主要变化 | 得到的结论 |
|---|---|---|
| V1 | 首个 PIT 5%--15% 横截面 Huber PatchTST | 宽 Rank IC 为正，February tail 负 |
| V2 | 行业分量 + 个股残差 + pairwise | 分解未修复 February tail |
| V3 | 新增 8 项 OHLCVA 重构 Feature | 宽 IC 小幅增加，tail 仍失败 |
| V4 | 训练 pair 使用完整 signal target percentile | 修正必要，但结果与 V3 几乎相同 |

后续审计发现旧版本还存在 outcome-population、signal weighting、source semantics 和 exact-resume 等更广泛问题，
因此 V5 回退到 dynamic12 + slow5，重新建立 infrastructure-clean 基线。

当前代码仍保留 V1/V2 的少量共享实现及冻结 SHA 路径。它们是兼容性依赖，不是活跃研究支线。审计者无需阅读
V1--V4 的训练脚本、长报告和历史 artifact；只需审计 [CODE_MAP.md](CODE_MAP.md) 列出的当前权威实现。

