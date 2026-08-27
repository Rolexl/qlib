# Cross-Sectional Alpha V5：120m Infrastructure-Clean 实验合同

## 1. 目的与状态

本实验只回答一个有界问题：在不使用未来 outcome 筛选股票的完整、成熟 signal-time PIT 截面上，使用冻结的 V5 信息集与 120m 分层模型后，是否存在能跨 January、February、March 稳定成立、并优于同人口 Ridge 的横截面排序能力。

机器合同是 `examples/cross_sectional_alpha_v5_infra_clean_120m/config.json`；本文解释其科学含义，不替代机器合同、SHA 身份或 gate manifest。正式执行只接受 `FROZEN_FOR_EXECUTION`、config SHA `707224a632b92d446eddb3c9617fef7573762a83d37f1380db0f6361c45e807c`，且 21-file implementation closure 与 implementation digest `5631d789e214de9accffc5358f4521d2067d95fa7f36e011ca3e4602a13b68f0` 全部匹配的配置。

该精确身份已完成一次正式 120m 训练及独立复算。训练本身正常结束，但科学门禁结论为 `FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL`；失败后保持停止，不扩展 horizon，也不读取 April。

本路线不是绝对收益产品、策略或可成交收益实验。它不授权多 horizon、April 及以后数据、refit、策略、回测、交易或远端推送。

## 2. 人口与时间协议

### 2.1 完整成熟 PIT 人口

样本人口定义为：

```text
complete segment-mature signal-time PIT population
independent of future execution state or future outcome validity
```

- 一个 segment 尾部若 120m target 尚未成熟，则整 signal purge；
- 对已经成熟的 signal，不得因某只股票未来缺失、停牌、企业行动 crossing、涨跌停或其他 outcome 状态删行；
- 每个成熟人口成员都必须收到模型分数；
- score percentile、Top10/Top20、Middle 和 Bottom buckets 均在完整人口上形成，未来 outcome mask 不得改变分桶；
- payoff、point loss 与 pairwise loss 只使用可观察的研究价格 outcome，并显式报告 tail coverage。

正式物化共 10,217,664 行、8,592 个成熟 signal，其中 9,668,058 行具有正式可观察 target。分区如下：

| 分区 | 半开时间范围 | 人口行 | Signals | 可观察 targets | 全截面零监督 signals |
|---|---|---:|---:|---:|---:|
| Train | `[2025-07-01, 2026-01-05)` | 7,276,152 | 6,024 | 6,874,262 | 125 |
| Select Valid | `[2026-01-05, 2026-02-02)` | 1,007,304 | 936 | 957,255 | 19 |
| February stress | `[2026-02-02, 2026-03-02)` | 707,328 | 624 | 670,973 | 13 |
| March stress | `[2026-03-02, 2026-04-01)` | 1,226,880 | 1,008 | 1,165,568 | 21 |

信号 stride 为 5 个官方分钟。`2026-04-01` 是 fail-closed unread cutoff。

### 2.2 Price-return observability mask

研究 outcome 是 source-semantics-v2 的 VWAP1 120m 价格收益：

- entry 与 exit VWAP1 均可观察的 entry/target limit-locked 行进入研究 target；
- 真正缺失、停牌或企业行动 crossing 行不进入监督；
- limit-locked 的可观察价格只表示价格结果，不表示该价格可成交；
- execution state 只用于诊断，不构成可交易性或净收益声明。

因此，V5 预测的是研究价格横截面偏离，不是执行感知、扣费后或可成交收益。

## 3. Target 与模型输出

同一个 signal 内，只用可观察 outcome 计算 pool/industry center：

```text
pool_relative      = stock_price_return - observed_pool_median
industry_component = observed_industry_median - observed_pool_median
stock_residual     = stock_price_return - observed_industry_median

pool_relative = industry_component + stock_residual
```

industry 少于 5 个可观察成员时回退到 pool center；pool center 至少需要 100 个可观察 outcome。模型输出 `industry_component` 与 `stock_residual` 两头，最终排序分数为两头相加。该分解没有改变最终的 pool-relative 研究目标。

## 4. 输入与模型冻结项

- 数据语义：source-semantics-v2；
- 动态输入：V5 frozen dynamic12；
- 慢变量：Train-only scaler 下的 slow5；
- 分类变量：effective-dated PIT industry；
- lookback：480 个官方分钟；
- horizon：只做 120m；
- backbone：`V5_HierarchicalTinyPatchTST_dynamic12_slow5_industry`；
- patch length / stride：30 / 15；
- `d_model=64`，2 层 encoder，4 heads，dropout 0.1；
- 参数量 preflight 期望值：160,050；
- 不使用 V3 reconstructed features，也不复用 V1--V4 scaler、checkpoint、optimizer、prediction 或 selection。

动态 12 项依次为：

1. 个股 1m 收益；
2. 个股 5m 收益；
3. 个股 20m VWAP 偏离；
4. 个股 20m 高低价振幅；
5. 个股 20m 实现波动；
6. 个股 20m 成交量比；
7. 个股 20m 成交额比；
8. 股票池 1m 平均收益；
9. 股票池 1m 上涨宽度；
10. 行业 5m 收益中位数；
11. 行业 1m 上涨宽度；
12. 行业 20m 成交额比中位数。

慢变量 5 项为 T-1 日收益、T-1 MA20 偏离、T-1 20 日波动、T-1 换手率和 T-1 对数市值。

## 5. Loss 与全局截面语义

一个完整 signal-time 截面才是一个逻辑训练单元。8 个 rank 只负责分摊同一截面的股票，不能各自在局部子截面上独立定义 loss。

总 loss 为：

```text
Huber(final) + 0.5 * Huber(industry) + 0.5 * Huber(residual)
+ 0.2 * global_pairwise
```

- Huber delta 为 1.0；
- point loss 的分母是该 signal 全 8 rank 的全局 observed rows；
- pairwise 使用同一完整 signal 的全局分数与 observed target percentile；
- 只抽取 percentile 距离至少 0.4 的 pair，每 signal 最多 4,096 对，temperature 1.0，seed `20260822`；
- 分数通过可微分 global all-gather 汇总，使 pairwise 梯度能回到各 rank；
- point/pair 的数值与梯度均按全局分母归一化，禁止按 rank 平均局部均值。

## 6. 训练协议与双时钟

- 8-GPU DDP、BF16；
- 每 rank、每 loader 8 个 DataLoader workers，prefetch factor 3；Train/Valid 两个 persistent worker pool 同时存在时，每 rank 有 16 个直接 workers、全局共 128 个；
- 1 epoch，peak learning rate `1e-4`；
- 5% warmup 后 cosine decay 到 0；
- weight decay 0.01，gradient clipping 1.0；
- 随机 seed `20260822`；
- full-signal sampler 在每个完整 PIT 截面消费完成后推进 cursor，checkpoint 保存 sampler、optimizer、scheduler、所有 rank RNG 与数据/代码身份。

确定性执行项同时冻结为：DDP `broadcast_buffers=true`、`bucket_cap_mb=25`、`find_unused_parameters=false`、`gradient_as_bucket_view=false`、`init_sync=true`、`static_graph=false`；AdamW `foreach=false`、`fused=false`；gradient clipping `foreach=false`。任何允许恢复的边界都必须已经形成稳定的 DDP reducer bucket 生命周期。

训练同时保留两个不可混淆的时钟：

| 时钟 | 推进条件 | 用途 |
|---|---|---|
| `consumed_signal_count` | 每个完整成熟 signal 完成 forward | 人口覆盖、sampler cursor、精确 resume |
| `supervised_update_step` | signal 至少有 1 个 observed target 并完成 optimizer update | scheduler、eval250、checkpoint selection |

178 个全截面零监督 signal 仍必须对完整人口做 eval-mode/no-grad/finite forward，但不得计算 point/pair loss，不得更新 optimizer、scheduler 或 RNG。Train 每 epoch 预计消费 6,024 个 signal，其中 5,899 个 supervised updates、125 个零监督 forwards。

## 7. January 选择与冻结迁移

每 250 个 `supervised_update_step`：

1. 记录当前 Train window 的 point/pair/component loss；
2. 在完整、固定 January 人口上评估；
3. 保存可精确恢复的 `latest.pt`；
4. 只允许满足 January `daily Rank IC > 0` 的 checkpoint 进入候选集；
5. 候选按 January `Top20−Middle` 最大选择，再以 `Top10−Middle`、更早 step 依次打破平局。

正式候选不允许在无正 Rank IC 时 fallback。若所有 checkpoint 都不满足严格约束，立即产生 no-selectable terminal manifest，停止 February/March，不得用 stress period 反选 checkpoint。

只有一个 January 选出的冻结 checkpoint 可依次用于 February 与 March stress。两段结果都不能反向改变训练、配置或 checkpoint。

## 8. Baseline、指标与 bootstrap

正式 comparator 是同一完整 PIT 人口的 streaming endpoint Ridge：只用 Train observed targets 拟合，对全部成熟人口打分，并且只在 January 定 alpha。Ridge 无正 Rank IC 时的 Top20/Top10/较小 alpha fallback 只用于给 baseline 固定身份，不是候选模型的 continuation gate。

核心评估包括：

- daily Rank IC 及其 date-block 下界；
- full-population Top10/Top20−Middle spread；
- within-industry residual 排序；
- winner capture、loser contamination；
- normal 与 limit-locked outcome 分组；
- Top20 observed outcome coverage；
- 相对同人口 Ridge 的 Rank IC 与 Top20 增量。

bootstrap 固定为 ordinary noncircular moving block：5 个交易日 block、5,000 次、seed `20260822`，不允许环形拼接末尾和开头。

## 9. 预注册终止门

V5 只有同时满足以下五项才可得到 `PASS_V5_INFRA_CLEAN_DEVELOPMENT_EVIDENCE`：

| Gate | 要求 |
|---|---|
| Rank 稳定性 | January、February、March 的 daily Rank IC 5% block lower bound 全部 `> 0` |
| Tail 方向 | 三段 full-population `Top20−Middle` 全部 `> 0` |
| Rank 增量 | 相对同人口 Ridge 的 Rank IC 增量 5% block lower bound 至少 2/3 段 `> 0` |
| Tail 增量 | 相对 Ridge 的 Top20−Middle 增量 5% block lower bound 至少 2/3 段 `> 0` |
| Outcome coverage | 三段 Top20 observed coverage 全部 `>= 0.8` |

任一 requirement 不满足即为：

```text
FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL
```

失败后不得扩展到多 horizon，不得读取 April，也不得以调参、换 checkpoint 或重定义人口绕过终止门。

## 10. 执行顺序与完整性

固定顺序为：

```text
Outcome audit PASS
  -> materialization/scaler PASS
  -> formal preflight PASS
  -> sanity PASS + exact-population Ridge ready
  -> fresh-process exact resume PASS + independent verification
  -> 8-GPU BF16 runtime profile PASS
  -> one 120m formal training
  -> January selection
  -> frozen February/March stress
  -> independent verification
  -> terminal decision
```

fresh-process exact resume 必须由两个彼此独立的 8-rank `torchrun` 作业完成，并精确比较 checkpoint tree、全字段 batch hash、loss、双时钟、sampler/optimizer/scheduler、各 rank RNG 与进程身份。reference 必须自然训练到 reducer 成熟，禁止 priming；fresh replay 与正式 `--resume` 才允许在恢复前执行 2 次、每 rank 1 row、BF16、全零合成输入的 forward/backward reducer priming。priming 不得推进 optimizer、scheduler、sampler 或双时钟；清空梯度后必须重新恢复 checkpoint 与各 rank RNG，并验证 restored-boundary full tree exact。same-process rewind 禁止 priming并保留既有 reducer。runtime profile 必须重新独立验证 fresh-process 证据，并同时验证 same-process rewind 与 PSS/cgroup 资源门。

每个正式训练始终必须交付 `loss_curve.json`、`TRAIN_VALID_LOSS_CURVE.png`、`PER_HEAD_TRAIN_VALID_LOSS_CURVES.png` 与 `latest.pt`。`best.pt` 仅在至少一个 January checkpoint 满足 `daily Rank IC > 0` 时生成；若无可选候选，必须终止，并保证 `best.pt` 及 February/March transfer 预测不存在。正式 verifier 复算人口、预测、指标、bootstrap、checkpoint、双时钟及文件 SHA；post-hoc clean-room verifier 再用隔离实现复算核心科学结论。

最终冻结身份下，preflight、sanity、同人口 Ridge、fresh-process exact resume 和 8-GPU BF16 runtime profile 均已 PASS。一次正式 120m 训练随后完整消费 6,024 个 Train signals，在 January 选出 step 2,000，并冻结迁移至 February/March；正式 verifier 已复算人口、指标、bootstrap、checkpoint、双时钟和 SHA。终局仅通过 Rank 稳定性与 coverage 两门，Tail 方向及相对 Ridge 的 Rank/Tail 增量三门失败，因此已按预注册规则终止。全程 `april_or_later_read=false`，且未执行多 horizon、refit、策略、回测、交易或远端推送。

正式 verifier 与训练端共享 V5 evaluation helper，因此它属于独立进程/工件验证，而非计算实现隔离。终局之后又执行了一次只读、post-hoc clean-room 复算：该脚本不导入任何 Qlib/V5 helper，在独立目录从冻结 prediction、PIT population reference、Ridge prediction、loss curve 和 config 重新实现 selector、核心指标、noncircular bootstrap 与五门 gate。它与正式结果的最大绝对差为 `0.0`，但不属于冻结 21-file identity，也不改变预注册 terminal decision。

## 11. 证据入口

- [OUTCOME_POPULATION_AUDIT.md](OUTCOME_POPULATION_AUDIT.md)
- [MATERIALIZATION_AND_SCALER_REPORT.md](MATERIALIZATION_AND_SCALER_REPORT.md)
- `artifacts/cross_sectional_alpha_v5_infra_clean_120m/outcome_population_audit_v1/manifest.json`
- `data/cross_sectional_alpha_v5_infra_clean_120m/materialization_v1/manifest.json`
- `artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/preparation/manifest.json`
- [INFRASTRUCTURE_REMEDIATION.md](INFRASTRUCTURE_REMEDIATION.md)
- preflight：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/preflight/manifest.json`，SHA-256 `b1ce0d754fade9a638701fffcc0d4de0f4cc3be98dfd59d7e0d6046d9507c664`
- sanity：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/sanity/manifest.json`，SHA-256 `c0856c372cf06bc76916e42995e449ceeb364ca7f1dbc68d3a0b1fd38e896de4`
- exact-population Ridge：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/comparators/ridge/manifest.json`，SHA-256 `d9fbbb4e629574e90b9eaa4c7924d81ba0db91bc2f7e3f19a5f54a222ea1654a`
- fresh-process exact resume：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/fresh_resume_probe_v2/manifest.json`，SHA-256 `69a5f0389d427b11141996f28f23456c5033b673e31867e4681679f2150576c1`
- 8-GPU BF16 runtime：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/runtime_profile/manifest.json`，SHA-256 `3828feb796ea699dd66e3252fb13751ad5158e4bf5cb9d0c7ea77b4b05a27571`
- 正式训练：[TRAINING_REPORT.md](TRAINING_REPORT.md)，machine manifest SHA-256 `0ae8e130235d6e083c491b745d59ee64693a021396a9b9773029801f41e5cba2`
- 独立终局验证：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/training_120m/verification_manifest.json`，SHA-256 `01bbb01358cf49415b262902a054195c7c12b9a11bff66bf4e7bf74d3c7dc710`
- post-hoc clean-room 复算：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/cleanroom_verification/manifest.json`，SHA-256 `19bd37d0f1662b8a86f59a55d2ea1cb482b841632568d075e2a0108d2ddea3c1`；复算代码 SHA-256 `112fd304b5b4aecb4c8ee6a1d6fb565be7d41a5267d7ed4332bd345e2987405d`
