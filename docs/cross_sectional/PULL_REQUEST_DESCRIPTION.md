# PR：自包含的横截面排序 V5+ 研究路线

## 概述

本 PR 提交当前横截面排序研究主线，阅读和运行起点为 infrastructure-clean V5。
历史 V1—V4、已经停止的 V6 支线以及绝对收益预测实验均不在本 PR 范围内。

建议按以下顺序审阅：

```text
V5 infrastructure-clean 基线
  → V7 PIT20 5%—10% candidate-mid80 股票池
  → 同人口 Rank-Ridge / Return-Ridge 基线
  → V8A—V8D 有界 Objective 对照实验
  → 仓库统一 Rank 评测合同
```

## 本 PR 解决的问题

- 在读取未来 outcome 之前冻结完整 signal-time PIT 人口。
- Label、股票池/行业中心、target percentile 和 TopK 身份不受未来可观测性反向影响。
- DDP 使用完整 signal 的 global objective，每个 signal 只执行一次 logical update。
- Train/January 边界按 target end-time purge。
- Scaler 只使用 Train 拟合，checkpoint 支持 exact resume。
- 每次正式训练保存 step 级 Train/Valid 曲线及冻结推理数据。
- Rank 评测包含同人口 Ridge、宽截面 Rank IC、Top-tail spread、配对 block bootstrap、
  收益点预测诊断和分组稳定性诊断。
- Rank 的源读取与 Feature 内核已经自包含，不再 import absolute-return 实验包。

## 冻结实验合同

- 股票池：使用截至 T-1 的最近 20 个交易所交易日，要求自由流通换手率 20/20 有效；
  先筛选 5%—10%，再保留候选池内部 P10—P90。
- 数据频率 / signal stride / lookback / horizon：1 分钟 / 5 分钟 / 480 分钟 / 120 分钟。
- 模型：hierarchical Tiny PatchTST，`d_model=64`、2 层 encoder、4 个 attention heads、
  dropout 0.1，参数量约 16 万。
- Train：`[2025-07-01, 2026-01-05)`，按 target end-time purge。
- January：checkpoint-selection Development。
- February/March：使用同一冻结 checkpoint 做时间迁移评测。
- Fail-closed 未读边界：`2026-04-01`。
- 不包含 final refit、策略、回测或交易。

## 阶段性结果

V5 修复了人口、监督、DDP、checkpoint 和验证基础设施问题，但 February 的高分 tail 仍然失败。
V7 只改变 PIT rule，PatchTST 仍未形成稳定的同人口 Ridge 增量。V8A—V8D 固定人口、数据、
模型容量、seed、optimizer 和时间切分，只改变排序 Objective。

| 模型 | January Rank IC / Top20 | February Rank IC / Top20 | March Rank IC / Top20 |
|---|---:|---:|---:|
| Rank-Ridge | 0.0630 / +2.07 bp | 0.0466 / +4.25 bp | 0.0379 / +4.97 bp |
| V8A percentile Huber | 0.0570 / +8.10 bp | 0.0196 / -3.77 bp | 0.0130 / -3.62 bp |
| V8B listwise CE | 0.0383 / +7.76 bp | 0.0319 / -6.11 bp | 0.0077 / +3.17 bp |
| V8C Soft-Spearman | 0.0395 / -0.15 bp | 0.0188 / -0.53 bp | 0.0529 / +4.87 bp |
| V8D LambdaRank | 0.0330 / +5.93 bp | -0.0084 / -1.20 bp | 0.0143 / +5.75 bp |

本阶段得到的是一个负面但有价值的科学结论：当前 OHLCVA 中存在可迁移的低维宽截面线性信息，
但四种 PatchTST Objective 均未产生相对 Rank-Ridge 的稳定非线性增量，也未形成跨期稳定的
Top20 winner selection。下一轮主动变量应当是真正新增的 PIT 信息或明确的时变状态，而不是第五种排序 Loss。

## 审阅入口

建议从以下文件开始：

- `docs/cross_sectional_rank_audit_v1/README.md`
- `docs/cross_sectional_rank_audit_v1/CODE_MAP.md`
- `docs/cross_sectional_rank_audit_v1/SYSTEM_CONTRACT.md`
- `docs/cross_sectional_rank_audit_v1/EXPERIMENT_RESULTS.md`
- `docs/cross_sectional_rank_audit_v1/KNOWN_LIMITATIONS.md`
- `docs/cross_sectional/evidence/README.md`

机器审计 manifest 固定了权威审阅文件及其 SHA-256 身份。

## 验证结果

```text
Rank 专属测试：127 passed，8 skipped
git diff --check：PASS
Rank 范围直接 import absolute-return：0
```

Skipped 测试依赖可选 CUDA/NCCL 或正式运行资源；CPU/Gloo DDP objective 等价性和 exact-resume
测试已经通过。V5/V7/V8 的轻量原始诊断 JSON/CSV/日志已经提交在 `docs/cross_sectional/evidence/`；
原始数据、checkpoint 和冻结 prediction 不提交到 Git，本地 artifact surface verifier 仍需要配套的受治理实验产物。
