# 横截面排序当前主线

当前唯一阅读入口是
[`cross_sectional_rank_audit_v1`](../cross_sectional_rank_audit_v1/README.md)。

```text
V5 infrastructure-clean semantics
  -> V7 PIT20 5%--10% candidate-mid80
  -> Rank-Ridge / Return-Ridge
  -> V8A--V8D objective study
  -> repository-wide Rank evaluation standard
```

V5 之前的历史版本、已停止的损失支线、旧 `courage_strict_*` 以及 superseded V8 rank-target alias 已于 2026-08-27 从当前工作区移出，
保存在可恢复外部归档。它们不再属于当前候选模型或主要代码审计面。

当前运行时、配置、测试和审计入口不再依赖 V5 以前的代码。共享模型已迁入
`qlib/contrib/model/cross_sectional_alpha_v5_backbone.py`，并完成逐值、逐输入梯度和逐参数梯度等价检查。

主要文档：

- [Rank 实验文档与推理数据标准](RANK_EXPERIMENT_DOCUMENT_AND_INFERENCE_STANDARD.md)
- [Rank 实验统一目录](RANK_EXPERIMENT_CATALOG.md)
- [系统合同](../cross_sectional_rank_audit_v1/SYSTEM_CONTRACT.md)
- [权威代码地图](../cross_sectional_rank_audit_v1/CODE_MAP.md)
- [阶段性结果](../cross_sectional_rank_audit_v1/EXPERIMENT_RESULTS.md)
- [已知限制](../cross_sectional_rank_audit_v1/KNOWN_LIMITATIONS.md)
- [审计清单](../cross_sectional_rank_audit_v1/REVIEW_CHECKLIST.md)
- [统一 Rank 评测标准](../CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md)
- [历史清理与恢复记录](../cross_sectional_rank_audit_v1/CLEANUP_AND_RECOVERY.md)
- [V5 backbone 等价迁移证据](../cross_sectional_rank_audit_v1/V5_BACKBONE_MIGRATION.md)
- [V5/V7/V8 原始诊断证据](evidence/README.md)
