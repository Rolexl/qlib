# V8D LambdaRank 120m

正式状态：`FAIL_V8D_LAMBDARANK_NDCG20_STOP_NO_SEMANTIC_OR_WEIGHT_SEARCH_NO_APRIL`；best step `250`。

V8D 固定 V7 人口、Feature、Label、模型容量和训练协议，只替换为预注册 NDCG@20 LambdaRank objective。

阅读顺序：[实验合同](EXPERIMENT_CONTRACT.md) → [sanity](PREFLIGHT_AND_SANITY.md) →
[训练报告](TRAINING_REPORT.md) → [统一评测](EVALUATION_REPORT.md) → [推理数据](INFERENCE_DATA.md)。

Artifact：`artifacts/cross_sectional_alpha_v8d_lambdarank_120m/run_v1/training_120m/`。

