# V8C SoftRank 训练前检查

状态：`PASS_V8C_SOFTRANK_PREFLIGHT`。

## 代码与 exact-resume 基础设施

- V8C objective 及继承的 full-signal sampler/exact-resume/execution tests：`36 passed, 1 skipped`；
- soft-rank 近似冻结为 pairwise sigmoid，score 按 detached signal std 标准化，std floor
  `0.001`、temperature `0.1`、chunk rows `128`；
- unobservable outcome 行仍参与完整 PIT forward，但对 Soft-Spearman/return supervision 的梯度为零；
- zero/singleton-supervision signal fail-closed，正式训练对 zero-supervision 走既有 no-grad population-forward 分支。

## 8-GPU 完整 signal 梯度等价性

使用 `637` 行人口、`599` 行 observable 的非整除 8-rank signal：

- 分布式 reduced loss：`1.0798120975`；单卡全列表参考：`1.0798120499`；
- 参数梯度最大绝对误差：`3.2596e-8`；最大相对误差：`6.8338e-7`；
- rank0 峰值显存：`67,117,056` bytes；单次 full-signal forward/backward 约 `0.569s`；
- optimizer steps：`0`。

判定：`PASS_V8C_8GPU_FULL_SIGNAL_GRADIENT_EQUIVALENCE`。

## 固定真实样本过拟合

取一个 Train signal 的固定 `256` 条真实 observed sequence，dropout=`0`，AdamW
lr=`0.003`，训练 `1000` updates：

- Soft-Spearman correlation：`-0.126081 → 0.999984`；
- Soft-Spearman loss：`1.126081 → 0.0000157`；
- return Huber：`0.752440 → 0.0001869`。

判定：`PASS_V8C_FIXED_256_REAL_SEQUENCE_OVERFIT`。该检查不产生正式 checkpoint，不读取 April。
