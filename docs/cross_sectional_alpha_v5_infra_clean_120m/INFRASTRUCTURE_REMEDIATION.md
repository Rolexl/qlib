# Cross-Sectional Alpha V5：mmap / ENOMEM 与 DDP exact-resume 基础设施修复记录

## 1. 结论

首次 8-rank sanity 尝试暴露的是 per-process virtual memory area（VMA）/ mmap 数量上限，不是物理内存、GPU 显存、数据内容或训练目标失败。后续 fresh-process resume 又暴露了 DDP reducer bucket 生命周期没有随普通 checkpoint 序列化的问题；正式 verifier 还发现了三个只影响审计判定、不改变训练数值的读取/人口断言缺陷。

修复保持数据、人口、target、feature、scaler 和模型科学合同不变：执行层显式管理 provider mmap cache 生命周期，将 Ridge 的 symbol-major cache 限定为 1，并为 fresh-process DDP resume 增加受合同约束的 reducer priming 与完整恢复边界复核。原失败或被取代的执行身份均可恢复地移入 `.work/`，没有伪装为正式结果。

## 2. 首次失败事实

失败尝试保存在：

```text
.work/v5_infra_enomem_attempt_config_04935bad_20260823T004007/
```

该尝试的 preflight 对应 config SHA `04935bad192980a84c6fcaae8baf9a3721f1bd81312441faa3aacf2632d56099`，decision 为 `PASS_V5_FORMAL_PREFLIGHT`。随后 small-sample overfit 已写出部分曲线，但在进入后续 January shuffled-label 阶段时发生 `ENOMEM`，没有生成正式 `sanity/manifest.json`。

因此：

- `small_sample_overfit_curve.json` 只是故障前诊断轨迹；
- 它不能单独升级为 `PASS_V5_SANITY`；
- initialization-only、trained shuffled-label null 与完整 sanity gate 在该尝试中均未形成可接受闭包；
- 没有 runtime、formal training 或模型效果结论可从该尝试推出。

## 3. 根因定位

主机 `vm.max_map_count` 为 65,530。V5 provider 每缓存一个 symbol 会持有 46 个独立 NumPy memmap。正式训练 cache capacity 为 1,024，因此一个满 cache 理论上持有：

```text
1,024 symbols * 46 mmaps/symbol = 47,104 provider mmaps
```

再叠加 Python、PyTorch、共享库、allocator 和其他映射后，实测单 cache 进程已有 49,674 个 maps。

失败路径是：rank 父进程先直接读取固定 Train 样本并留下 Train cache；随后 DataLoader 以 `fork` 启动 January worker。worker 继承父进程已存在的 maps，又逐步建立自己的 Valid cache。叠加后实测达到 65,495 maps，距离系统上限只剩 35；下一次 mmap 创建失败并表现为 `ENOMEM`。

这也解释了为何机器仍有大量物理内存却会报内存不足：Linux 在创建新 VMA 时先撞到 `vm.max_map_count`，错误码仍是 ENOMEM。

## 4. 修复内容

### 4.1 执行层显式关闭 cache

新增的 phase-boundary cleanup 会先 fail-closed 检查：

- Dataset 私有 cache 必须是预期的有序缓存；
- 每个 cached symbol 必须恰有 46 个 provider arrays；
- 每个 array 必须是仍处于打开状态的 `np.memmap`。

检查通过后才逐项移出 cache 并关闭底层 mmap。它释放的是执行期映射，不改变任何 tensor 已复制的数据，也不修改 provider bin 或 materialized dataset bytes。

sanity 的关键顺序为：

1. 从 Train 读取固定小样本并把 batch tensor 完整持有；
2. 在 fork January DataLoader workers 之前关闭父进程 Train cache；
3. 再建立完整 January evaluation loader；
4. 各阶段结束后释放对应 cache。

formal runtime/training 必须保证 fork 新 worker pool 前，父进程没有遗留由直接索引填充的 1,024-symbol cache；persistent Train/Valid workers 的 cache 则保持进程隔离并由 runtime resource gate 实测。任何由 rank 主进程直接填充、且阶段结束后不再使用的 dataset cache 都必须显式释放，禁止在同一进程生命周期内无界叠加。

### 4.2 Ridge 使用 cache capacity 1

Ridge 按 symbol-major streaming 顺序访问数据，不需要保留 1,024 个 symbol。其专用常量固定为：

```text
RIDGE_SYMBOL_MAJOR_CACHE_CAPACITY = 1
```

每个 period 预测结束后，无论成功或异常，都关闭该 dataset cache。这个设置只改变 mmap 复用策略，不改变 Ridge 设计矩阵、训练人口、预测人口、alpha selection 或输出数值定义。

### 4.3 不通过系统参数掩盖问题

本修复没有依赖提高 `vm.max_map_count`，也没有通过删人口、减 feature、改 lookback 或换 dataset 绕开故障。正式 runtime profile 仍必须实际记录每 rank/process 的 maps、FD、RSS、PSS、USS、cgroup v2 状态与 host available memory。RSS 只作为诊断值，PSS 才是共享页按比例分摊后的物理占用分母。预注册资源门为：

- VMA 使用不超过 `vm.max_map_count` 的 85%；
- FD 使用不超过 soft limit 的 80%；
- `smaps_rollup` 必须满足 `USS <= PSS <= RSS`，且 PSS 分解自洽；
- host `MemAvailable` 至少 64 GiB，且至少为全部被测 process-tree PSS 的 2 倍；
- cgroup v2 effective headroom 同样至少 64 GiB，且至少为全部被测 process-tree PSS 的 2 倍；
- swap 使用量必须为 0，`memory.events.local` 在 profile 前后不得增加；
- VMA、FD、cgroup 与 host 任一证据缺失或越界都 fail-closed。

最终冻结身份已实际通过这些资源门，decision 为 `PASS_V5_8GPU_BF16_RUNTIME_PROFILE`；对应 machine manifest SHA-256 为 `3828feb796ea699dd66e3252fb13751ad5158e4bf5cb9d0c7ea77b4b05a27571`。

### 4.4 DDP reducer lifecycle 与 exact resume

旧 fresh replay 的 tiny mismatch 来自 DDP reducer bucket lifecycle：模型、optimizer、scheduler、sampler 与 RNG 可以写入 checkpoint，但 reducer 的运行期 bucket 状态不会由普通 PyTorch checkpoint 自动保存。为使 fresh-process 恢复与不中断参考路径逐字段一致，最终修复冻结了 DDP 选项、AdamW/gradient-clip 的 `foreach=false`，并增加 resume-only reducer priming：

- reference、正式 fresh start 与 same-process rewind 禁止 priming；
- fresh replay 或正式 `--resume` 才执行 2 次、每 rank 1 row、BF16、全零合成输入的 forward/backward；
- priming 不推进 optimizer、scheduler、sampler、`consumed_signal_count` 或 `supervised_update_step`；
- 清空梯度后重新恢复原 checkpoint 与各 rank RNG；
- 恢复后必须验证完整 checkpoint tree、模型状态、空 optimizer 状态、全梯度为 `None` 和 rebuilt buckets。

两个独立 8-rank `torchrun` 作业最终通过：checkpoint tree、restored-boundary tree、逐 rank batch/loss/双时钟与 gradient tree 均 exact，8 个 rank 的 priming 与 reducer-ready 证据均成立，且 reference/replay 进程身份不重叠。fresh-process manifest SHA-256 为 `69a5f0389d427b11141996f28f23456c5033b673e31867e4681679f2150576c1`。`reference_after.pt` 与 `replay_after.pt` 的序列化文件 SHA 不要求相同；正式 verifier 比较的是完整数值树，因为 PyTorch 序列化字节本身不构成 tensor-tree identity。

### 4.5 正式 verifier 的语义修复与 clean-room 加固

在不改变任何训练输出的前提下，正式 verifier 修复了三项审计实现问题：

1. pandas 读取 Ridge alpha-selection CSV 时使用 `float_precision="round_trip"`，避免默认 parser 缩短十进制后导致 exact comparison 误报；
2. 正式 Train 数据身份从 preflight、preparation 与 scaler 三份证据中的 Train slice hash 共识重建，不再误用 Train+January+February+March 聚合物化 hash；
3. February/March 已完整成熟时允许 maturity-dropped 子集为空，同时保留 signal-cell 完整性与一致性断言。

这三项均有回归测试覆盖。它们只修复 verifier 对既有字节的解释，不更改数据、预测、指标或 terminal gate。正式 verifier 是独立进程和独立工件绑定，但仍与训练端共享 V5 evaluation helper；为排除共享实现同时漏错的风险，终局后另加了不导入 Qlib/V5 helper 的 post-hoc clean-room 复算器。它独立实现人口对齐、selector、daily Rank IC、full-population tail、5 日非循环 bootstrap、Ridge 配对增量与五门 gate，结果与正式 manifest 的最大绝对差为 `0.0`。

## 5. 数据身份未变化

修复前后以下正式数据身份保持不变：

| 对象 | SHA-256 |
|---|---|
| materialization config | `fefa2434a0436d7c6424cf8e65b887a07ef9149a9b85deaed0b6fd2d72be1f2b` |
| materialization manifest | `be77446295840b4adf67b77b691297c7b5cb82d01eaa9b04decd39a41c51cabc` |
| preparation manifest | `1ddb03d8f6bba65a9531bef61150688059163be4d1b557d1f2fdbca11b2439ec` |
| Train-only scalers | `3571c015e2513a8e5d17d1595e62a0837dfd32d840b9654491e5ca111dab7518` |
| materialized references parquet | `300039ecd2468867363acd553a5f941806bf4118f5e508d413f9b8ca1b8416f5` |
| outcome population parquet | `9e06411af3d3743e041387a8a68cb0bda9bb56540ad957f007a9cb7da9440300` |

没有重建或改写 dataset/scaler，也没有改变 10,217,664 行完整成熟人口、9,668,058 个 observed targets 或 178 个零监督 signals。

## 6. 修复后的静态与分布式验证

在冻结正式运行身份前，基础设施改动完成了以下代码级验证：

- 当前 V5 suite：`96 passed, 2 skipped`；
- 2 个显式 2-GPU NCCL smoke 均通过：
  1. differentiable global pairwise 的分布式梯度与单进程完整截面参考一致；
  2. DDP 下 `zero-supervision -> supervised` 连续信号能保持双时钟、参数同步与后续更新正确。

静态测试本身不等价于正式 gate；最终冻结身份已分别取得 `PASS_V5_SANITY`、`PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE` 与 `PASS_V5_8GPU_BF16_RUNTIME_PROFILE` 的 machine closure。runtime 使用 8 GPU BF16、每 rank/loader 8 workers、两个 persistent pools 合计 128 workers；实测 `29,027.70 rows/s`、`24.1803 signals/s`，单卡峰值显存 `599,104,000 bytes`，process-tree PSS `85,361,263,616 bytes`，swap 为 0、cgroup memory event 增量为 0。训练加 24 次完整 January validation 的运行期估算为 `803.18s`（约 13.39 分钟），不含终局迁移与 artifact 序列化。

一次修复后 preflight 快照曾记录：真实 2-worker DataLoader 读取完整 signal 1,387 行、rank0 174 行，模型参数量 160,050，`april_or_later_read=false`，且未执行模型训练。最终正式 preflight 在 config SHA `707224a632b92d446eddb3c9617fef7573762a83d37f1380db0f6361c45e807c`、implementation identity `5631d789e214de9accffc5358f4521d2067d95fa7f36e011ca3e4602a13b68f0` 下通过，manifest SHA-256 为 `b1ce0d754fade9a638701fffcc0d4de0f4cc3be98dfd59d7e0d6046d9507c664`。旧快照仍是历史证据，不能跨代码身份复用。

## 7. 正式恢复条件

基础设施故障恢复后已按顺序完成：

```text
final-code-matching preflight
  -> complete sanity manifest
  -> exact-population Ridge manifest
  -> two independent 8-rank fresh-process exact-resume jobs
  -> independent fresh-resume evidence verification
  -> 8-GPU BF16 runtime profile
  -> formal 120m training
  -> independent verification
```

fresh-process 门要求 reference 与 replay 分别由全新的 8-rank `torchrun` 作业执行，逐项精确比较 checkpoint tree、全字段 batch hash、loss、双时钟、sampler/optimizer/scheduler、各 rank RNG 与进程身份。runtime profile 还必须重新验证该证据，并同时验证同进程 rewind；两种恢复语义缺一不可。

正式结果为：preflight PASS、sanity PASS、exact-population Ridge ready、fresh-process exact resume PASS、runtime PASS、一次正式 120m 训练正常完成、独立验证 PASS。训练的科学 gate 则为 `FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL`，因此实验已按合同停止。不得把旧 `.work/` 中的 partial overfit curve 复制回正式 artifact，也不得因基础设施已修复而放宽 January selector、terminal gate 或 April 边界。

当前 run directory 在正式 verifier 写入 `verification_manifest.json` 后视为不可变闭包。training manifest 的文件清单是在 verifier 运行前冻结的，因此不得再对同一路径调用 `train.py`；否则追加的验证文件会被训练端的 extra-file fail-closed 检查拒绝。未来若需复现实验，应使用新的 versioned run directory，而不是改写本次已验证闭包。

## 8. 相关文档

- [EXPERIMENT_CONTRACT.md](EXPERIMENT_CONTRACT.md)
- [OUTCOME_POPULATION_AUDIT.md](OUTCOME_POPULATION_AUDIT.md)
- [MATERIALIZATION_AND_SCALER_REPORT.md](MATERIALIZATION_AND_SCALER_REPORT.md)
- preflight manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/preflight/manifest.json`，SHA-256 `b1ce0d754fade9a638701fffcc0d4de0f4cc3be98dfd59d7e0d6046d9507c664`
- sanity manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/sanity/manifest.json`，SHA-256 `c0856c372cf06bc76916e42995e449ceeb364ca7f1dbc68d3a0b1fd38e896de4`
- Ridge manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/comparators/ridge/manifest.json`，SHA-256 `d9fbbb4e629574e90b9eaa4c7924d81ba0db91bc2f7e3f19a5f54a222ea1654a`
- fresh-process resume manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/fresh_resume_probe_v2/manifest.json`，SHA-256 `69a5f0389d427b11141996f28f23456c5033b673e31867e4681679f2150576c1`
- runtime manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/runtime_profile/manifest.json`，SHA-256 `3828feb796ea699dd66e3252fb13751ad5158e4bf5cb9d0c7ea77b4b05a27571`
- 正式训练 manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/training_120m/manifest.json`，SHA-256 `0ae8e130235d6e083c491b745d59ee64693a021396a9b9773029801f41e5cba2`
- 独立验证 manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/training_120m/verification_manifest.json`，SHA-256 `01bbb01358cf49415b262902a054195c7c12b9a11bff66bf4e7bf74d3c7dc710`
- post-hoc clean-room manifest：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/cleanroom_verification/manifest.json`，SHA-256 `19bd37d0f1662b8a86f59a55d2ea1cb482b841632568d075e2a0108d2ddea3c1`
- clean-room 代码：`examples/cross_sectional_alpha_v5_infra_clean_120m/verify_cleanroom.py`，SHA-256 `112fd304b5b4aecb4c8ee6a1d6fb565be7d41a5267d7ed4332bd345e2987405d`
