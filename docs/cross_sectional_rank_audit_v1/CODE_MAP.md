# 权威代码地图

以下顺序是审计主路径。V5 之前的训练脚本、已停止的损失支线和重复报告不属于主审计面。

## A. 人口、Feature 与 Label

1. [`population.py`](../../qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/population.py)：完整成熟
   signal-time 人口与 outcome observability 语义。
2. [`V5 materialization.py`](../../qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/materialization.py)：
   VWAP1 outcome、pool/industry center 与 target component。
3. [`feature_kernels.py`](../../qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/feature_kernels.py)
   与 [`source_kernels.py`](../../qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/source_kernels.py)：
   rank 路线自包含的因果分钟 Feature 与不可变源读取内核；不 import absolute-return 实验包。
4. [`V7 provider.py`](../../qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/provider.py)：
   PIT20 5%--10% candidate-mid80 与按新池重算的分钟 provider。
5. [`V7 materialization.py`](../../qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization.py)：
   新池的物化、purge、身份和 scaler 输入。
6. [`V7 dataset.py`](../../qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/dataset.py)：
   sequence 读取、mask 与完整 signal batch。

## B. 模型与执行

7. [`cross_sectional_alpha_v5_backbone.py`](../../qlib/contrib/model/cross_sectional_alpha_v5_backbone.py)：
   V5 自包含的 `HierarchicalTinyPatchTST` backbone、模型几何与输入不变量。
8. [`cross_sectional_alpha_v5.py`](../../qlib/contrib/model/cross_sectional_alpha_v5.py)：global gather、完整
   signal pairwise 与损失基础函数。
9. [`cross_sectional_alpha_v5_execution.py`](../../qlib/contrib/model/cross_sectional_alpha_v5_execution.py)：
   logical signal update、DDP、验证、checkpoint 与 exact resume。

## C. 四种 objective

10. [`V8A rank target`](../../qlib/contrib/model/cross_sectional_alpha_v8_rank_target.py)
11. [`V8B listwise`](../../qlib/contrib/model/cross_sectional_alpha_v8b_listwise.py)
12. [`V8C SoftRank`](../../qlib/contrib/model/cross_sectional_alpha_v8c_softrank.py)
13. [`V8D LambdaRank`](../../qlib/contrib/model/cross_sectional_alpha_v8d_lambdarank.py)

训练入口分别为：

- [`V8A train.py`](../../examples/cross_sectional_alpha_v8a_rank_target_120m/train.py)
- [`V8B train.py`](../../examples/cross_sectional_alpha_v8b_listwise_120m/train.py)
- [`V8C train.py`](../../examples/cross_sectional_alpha_v8c_softrank_120m/train.py)
- [`V8D train.py`](../../examples/cross_sectional_alpha_v8d_lambdarank_120m/train.py)

## D. 基线与评测

14. [`evaluate_rank_ridge.py`](../../examples/cross_sectional_alpha_v8a_rank_target_120m/evaluate_rank_ridge.py)：
    同人口 Rank-Ridge。
15. [`evaluate_standard_rank.py`](../../examples/cross_sectional_alpha_v8_objective_study/evaluate_standard_rank.py)：
    统一冻结评测实现。
16. [`CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md`](../CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md)：
    仓库级评测合同。

## E. 机器合同和结果

- [`V7 training_config.json`](../../examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/training_config.json)
- [`V7 实验合同`](../cross_sectional_alpha_v7_pit20_5_10_mid80_120m/EXPERIMENT_CONTRACT.md)
- [`V7 Population/Ridge 审计`](../cross_sectional_alpha_v7_pit20_5_10_mid80_120m/POPULATION_AND_BASELINE_AUDIT.md)
- [`V8 objective 合同`](../cross_sectional_alpha_v8_objective_study/IMPLEMENTATION_PLAN.md)
- [`V8 统一评测`](../cross_sectional_alpha_v8_objective_study/STANDARD_RANK_EVALUATION.md)
- [`Rank 实验目录`](../cross_sectional/RANK_EXPERIMENT_CATALOG.md)
- [`文档与推理数据标准`](../cross_sectional/RANK_EXPERIMENT_DOCUMENT_AND_INFERENCE_STANDARD.md)
- [`机器 surface registry`](../../examples/cross_sectional_rank_audit_v1/rank_experiment_surfaces.json)
