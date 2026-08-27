# V8B Listwise 训练前检查

状态：`PASS_V8B_LISTWISE_PREFLIGHT`。

## 代码与数学检查

- 相关单元测试：`17 passed`；
- target/score temperature 均冻结为 `1.0`；
- unobservable outcome 行仍参与完整 PIT forward，但对 Listwise/return supervision 的梯度严格为零；
- zero-supervision signal fail-closed，正式训练走既有 no-grad population-forward 分支。

## 8-GPU 完整 signal 梯度等价性

使用 `637` 行人口、`599` 行 observable 的非整除 8-rank signal：

- 分布式 reduced loss：`6.66153555`；单卡全列表参考：`6.66153526`；
- 参数梯度最大绝对误差：`2.3842e-7`；最大相对误差：`4.6349e-7`；
- rank0 峰值显存：`67,116,544` bytes；
- optimizer steps：`0`。

判定：`PASS_V8B_8GPU_FULL_SIGNAL_GRADIENT_EQUIVALENCE`。

## 固定真实样本过拟合

取一个 Train signal 的固定 `256` 条真实 observed sequence，dropout=`0`，AdamW lr=`0.003`，训练
`1000` updates：

- Listwise CE：`5.607857 → 5.503469`；理论 target entropy=`5.503469`；
- return Huber：`0.752440 → 0.000000942`。

判定：`PASS_V8B_FIXED_256_REAL_SEQUENCE_OVERFIT`。该检查不产生正式 checkpoint，不读取 April。
