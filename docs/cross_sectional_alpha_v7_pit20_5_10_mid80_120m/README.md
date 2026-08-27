# V7 PIT20 5--10 mid80 120m

正式状态：`FAIL_V7_PIT_HYPOTHESIS_STOP_NO_SWEEP_NO_APRIL`；best step `1000`。

V7 唯一主动设计变化是每日使用 T-1 最近20个交易日完整换手率，在 5%--10% 候选池内保留 P10--P90；所有
pool-dependent Feature、Label、scaler 和 percentile 随新 Pool 因果重算。

阅读顺序：

1. [实验合同](EXPERIMENT_CONTRACT.md)
2. [Population 与 Ridge 审计](POPULATION_AND_BASELINE_AUDIT.md)
3. [训练报告](TRAINING_REPORT.md)
4. [统一评测入口](EVALUATION_REPORT.md)
5. [推理数据说明](INFERENCE_DATA.md)

Artifact：`artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/training_120m/`。

