# Rank 实验统一目录

| 实验 | 角色 | best step | 正式结论 | 文档入口 |
|---|---|---:|---|---|
| V5 infrastructure-clean | 修复人口与训练基础设施后的基线 | 2000 | `FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL` | [README](../cross_sectional_alpha_v5_infra_clean_120m/README.md) |
| V7 PIT20 5--10 mid80 | 新 PIT universe 单变量假设 | 1000 | `FAIL_V7_PIT_HYPOTHESIS_STOP_NO_SWEEP_NO_APRIL` | [README](../cross_sectional_alpha_v7_pit20_5_10_mid80_120m/README.md) |
| V8A rank target | percentile Huber + return Huber | 2250 | `FAIL_V8A_RANK_TARGET_STOP_NO_WEIGHT_SEARCH_NO_APRIL` | [README](../cross_sectional_alpha_v8a_rank_target_120m/README.md) |
| V8B listwise | listwise objective | 1250 | `FAIL_V8B_LISTWISE_STOP_NO_TEMPERATURE_OR_WEIGHT_SEARCH_NO_APRIL` | [README](../cross_sectional_alpha_v8b_listwise_120m/README.md) |
| V8C SoftRank | soft Spearman objective | 250 | `FAIL_V8C_SOFT_SPEARMAN_STOP_NO_APPROXIMATION_OR_WEIGHT_SEARCH_NO_APRIL` | [README](../cross_sectional_alpha_v8c_softrank_120m/README.md) |
| V8D LambdaRank | NDCG@20 LambdaRank objective | 250 | `FAIL_V8D_LAMBDARANK_NDCG20_STOP_NO_SEMANTIC_OR_WEIGHT_SEARCH_NO_APRIL` | [README](../cross_sectional_alpha_v8d_lambdarank_120m/README.md) |

统一比较入口：

- [V8A--D 标准 Rank 评测](../cross_sectional_alpha_v8_objective_study/STANDARD_RANK_EVALUATION.md)
- [V8A--D 最终比较](../cross_sectional_alpha_v8_objective_study/FINAL_COMPARISON.md)
- [机器 surface registry](../../examples/cross_sectional_rank_audit_v1/rank_experiment_surfaces.json)

