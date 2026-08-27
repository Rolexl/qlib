# Cross-sectional Rank Audit V1

状态：`AUDIT_READING_SURFACE_FROZEN_NO_MODEL_OR_DATA_CHANGE`。

本目录是当前横截面排序路线的唯一代码审计入口。它不创建新实验、不改写 V5--V8 的冻结结果，也不要求审计者
按 V1--V8 的历史顺序阅读。正式审计对象只有：

```text
V7 PIT20 5%--10% candidate-mid80
  -> 完整 signal-time 人口
  -> dynamic12 + slow5 + effective-dated industry
  -> 120m pool-relative VWAP1 Label
  -> 同人口 Rank/Return Ridge
  -> Tiny PatchTST + V8A--V8D objective
  -> January 选择、February/March Development 迁移
  -> 统一 Rank 评测
```

## 推荐阅读顺序

1. [系统合同](SYSTEM_CONTRACT.md)：数据、PIT、Feature、Label、模型、Loss、训练和时间边界。
2. [权威代码地图](CODE_MAP.md)：只列需要逐文件审计的实现，不列历史支线。
3. [实验结果](EXPERIMENT_RESULTS.md)：V5、V7、V8A--D 与 Ridge 的可比结论。
4. [已知限制](KNOWN_LIMITATIONS.md)：哪些是已修复 Bug，哪些仍是科学问题。
5. [审计清单](REVIEW_CHECKLIST.md)：建议逐项签字的检查项。
6. [历史压缩说明](LEGACY_LINEAGE.md)：V5 之前的路线只保留一页背景。
7. [清理与恢复记录](CLEANUP_AND_RECOVERY.md)：已移出内容、归档 SHA 与选择性恢复方式。
8. [V5 backbone 迁移](V5_BACKBONE_MIGRATION.md)：旧共享实现到 V5 自包含实现的逐值、逐梯度等价证据。
9. [实验文档与推理数据标准](../cross_sectional/RANK_EXPERIMENT_DOCUMENT_AND_INFERENCE_STANDARD.md)：六个正式实验的统一交付面。

机器可读权威文件及 SHA-256 位于
[`examples/cross_sectional_rank_audit_v1/audit_manifest.json`](../../examples/cross_sectional_rank_audit_v1/audit_manifest.json)。
运行以下命令可以确认审计入口没有指向已变化的文件：

```bash
/home/luoxiaolong/miniforge3/envs/acot/bin/python \
  examples/cross_sectional_rank_audit_v1/verify_audit_manifest.py

/home/luoxiaolong/miniforge3/envs/acot/bin/python \
  examples/cross_sectional_rank_audit_v1/verify_rank_experiment_surfaces.py
```

## 审计边界

- 当前科学主线和代码依赖都从 V5 infrastructure-clean 开始；此前版本不作为候选模型或运行时依赖。
- 当前人口、Feature 与 Label 以 V7 为准；V8A--D 只改变 objective。
- `HierarchicalTinyPatchTST` 已迁入 `cross_sectional_alpha_v5_backbone.py`，V5--V8 不再导入历史模型或数据模块。
- January、February、March 已共同用于 Development 研究；不得把其中最佳版本称为未触碰测试结果。
- April 及以后保持未读；本审计不授权训练、refit、策略、回测或交易。
- 不提交原始数据、Qlib bins、checkpoint、完整预测或凭据。
