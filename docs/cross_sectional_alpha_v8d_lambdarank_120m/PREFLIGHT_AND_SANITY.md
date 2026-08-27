# V8D LambdaRank NDCG@20% 训练前检查

状态：`PASS_V8D_LAMBDARANK_PREFLIGHT`。

## 代码、方向与 exact-resume

- V8D objective 及继承的 full-signal sampler/exact-resume/execution tests：`36 passed, 1 skipped`；
- toy 方向检查证明梯度下降会提高高 target-percentile 股票 score，降低低 percentile score；
- relevance 严格为 target percentile，不使用绝对收益或 winner/loser 共同极端标签；
- unobservable outcome 行仍参与完整 PIT forward，但对 LambdaRank/return supervision 梯度为零。

## 8-GPU 完整 signal 梯度等价性

使用 `637` 行人口、`599` 行 observable 的非整除 8-rank signal：

- NDCG@20% cutoff rows：`120`；非零 `ΔNDCG` pair：`64,620`；
- 分布式 reduced loss：`1.0579205036`；单卡全列表参考：`1.0579203367`；
- 参数梯度最大绝对误差：`5.3644e-7`；最大相对误差：`9.6395e-7`；
- rank0 峰值显存：`67,117,056` bytes；单次 profile 约 `0.604s`；optimizer steps：`0`。

判定：`PASS_V8D_8GPU_FULL_SIGNAL_GRADIENT_EQUIVALENCE`。

## 固定真实样本过拟合

取一个 Train signal 的固定 `256` 条真实 observed sequence，dropout=`0`，AdamW
lr=`0.003`，训练 `1000` updates：

- NDCG@20%：`0.330615 → 0.999882`；
- LambdaRank loss：`0.895244 → 0.0000202`；
- return Huber：`0.752440 → 0.00000720`。

判定：`PASS_V8D_FIXED_256_REAL_SEQUENCE_OVERFIT`。该检查不产生正式 checkpoint，不读取 April。
