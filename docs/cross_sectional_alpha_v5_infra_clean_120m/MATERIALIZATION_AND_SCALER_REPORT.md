# Cross-Sectional Alpha V5 数据物化与 Scaler 验收

## 结论

`cross_sectional_alpha_v5_infra_clean_120m` 的独立数据层已完成并通过验收：

- 仅使用 `2025-07-01` 至 `2026-04-01` 之前的数据；未读取 April 及以后；
- 使用 source-semantics-v2 的 core dynamic12、slow5、PIT industry，lookback 为 480；
- 仅按 segment cutoff 整体 purge 未成熟 signal；成熟 signal 内不按个股未来状态删行；
- pool/industry center 只使用同 signal 的 observed price outcomes；
- fresh feature/target scaler 仅在 Train 上拟合，未复用 V1--V4 scaler；
- 未执行模型训练、checkpoint selection、April evaluation、策略、回测、交易或远端推送。

最终 decision：

```text
PASS_V5_FULL_POPULATION_SOURCE_V2_MATERIALIZATION
PASS_V5_FRESH_TRAIN_ONLY_SCALERS
```

## 冻结身份

| 对象 | SHA-256 |
|---|---|
| `materialization_config.json` | `fefa2434a0436d7c6424cf8e65b887a07ef9149a9b85deaed0b6fd2d72be1f2b` |
| materialization manifest | `be77446295840b4adf67b77b691297c7b5cb82d01eaa9b04decd39a41c51cabc` |
| preparation runner | `d7108df5077219a27e94218ec3e15da279f81a103a63e260074415333ddd95ed` |
| preparation manifest | `1ddb03d8f6bba65a9531bef61150688059163be4d1b557d1f2fdbca11b2439ec` |
| Train scalers | `3571c015e2513a8e5d17d1595e62a0837dfd32d840b9654491e5ca111dab7518` |
| dataset loader | `79464a70ad11e3f57a42a921d28360f7c7851ab95efd0840170669234f3afba8` |
| source-v2 catalog | `b1670f45e4edb9d5d777db61823d5c0d84387ebc1171377eb0cda3154ea56847` |
| outcome audit manifest | `1b5f119b025489f58bf0de74e214d4970b1f10dc353c96cdf517dca2552ba4d3` |
| outcome population parquet | `9e06411af3d3743e041387a8a68cb0bda9bb56540ad957f007a9cb7da9440300` |

旧 preparation manifest `455ef4...`、旧 scaler `b53a98...` 以及中间 dataset 身份均已作废；可恢复副本位于 `.work/v5_dataset_materializer/`，不属于正式 artifact。

## Population 与 target

审计输入含 10,269,984 行、8,640 个 signal。按四个 segment 的 target cutoff 整 signal purge 后，正式物化保留：

| Period | Rows | Signals | Observed targets | Zero-observed signals |
|---|---:|---:|---:|---:|
| Train | 7,276,152 | 6,024 | 6,874,262 | 125 |
| January | 1,007,304 | 936 | 957,255 | 19 |
| February | 707,328 | 624 | 670,973 | 13 |
| March | 1,226,880 | 1,008 | 1,165,568 | 21 |
| Total | 10,217,664 | 8,592 | 9,668,058 | 178 |

48 个 segment 尾部未成熟 signal、52,320 行被整体 purge。其余 mature population 全部保留，包括 future missing、suspended、action crossing 和 limit-locked 状态；这些状态只影响监督 mask。

178 个 mature signal 的整个截面均无 observed target，主要对应系统性的 `ENTRY_MISSING_OR_INVALID`。它们是正式 full-population 的一部分，不能通过未来 outcome 删除。训练层必须完整 forward 并记录这些 signal，但不能对其计算 point/pair loss 或 optimizer update。

Target 定义：

```text
pool_relative = stock_price_return - observed_pool_median
industry_component = observed_industry_median - observed_pool_median
stock_residual = stock_price_return - observed_industry_median
pool_relative = industry_component + stock_residual
```

不足 5 个 observed members 的 industry 回退到 pool center；pool 最少需要 100 个 observed outcomes。正式验收中：

- raw price-observed rows：9,676,821；
- formal/target-observed rows：9,668,058；
- component sum 最大绝对误差：`2.4097971618175507e-08`；
- target percentile 全部位于 `[0,1]`；
- full-reference SHA：`92d7ee580ffe3ab308aa0825d33b46c49dcced9f1513e3c189ed483de17ca83a`。

## 物化文件

正式目录：`data/cross_sectional_alpha_v5_infra_clean_120m/materialization_v1/`

| 文件 | Shape / Rows | Dtype | Bytes | SHA-256 |
|---|---:|---|---:|---|
| `references_120m.parquet` | 10,217,664 rows / 36 columns | mixed | 468,355,203 | `300039ecd2468867363acd553a5f941806bf4118f5e508d413f9b8ca1b8416f5` |
| `pool_ret_1_mean.npy` | `(58080,)` | float32 | 232,448 | `bd8769c67aad3bb774346436ca2b93ed1f313b20dbb757ebf869211d082ee299` |
| `pool_positive_breadth_1.npy` | `(58080,)` | float32 | 232,448 | `a138fab2640a2ff5bfd9ef5a940e8f5e738ea514ca052d4a9b4b74e6d2343dac` |
| `pool_state_count.npy` | `(58080,)` | int32 | 232,448 | `5b212251bea6aefa063a931f008b7e3f49aae840f1d1bfec09cf37249932b8e7` |
| `turnover_t1_by_session.npy` | `(2162,242)` | float32 | 2,092,944 | `b2b09fa42b58368f2a6d429f767d0e40d88bf8f075e8aef79fa5a1fdde98cf3b` |
| `turnover_t1_available_by_session.npy` | `(2162,242)` | bool | 523,332 | `1ad02644da7d6ab4f062dd91bffeaddaa95e211de919ea5c4d803900163ee8fe` |
| `calendar_session_ordinal.npy` | `(58080,)` | int16 | 116,288 | `b4b66f920eb3b738e41c68776082d7f6a9ad8bb2a8350d2d2895000fe21ffa4d` |

Payload 共 7 个文件、471,785,111 bytes。物化 preflight 对实际使用的 48 fields × 2,162 symbols，共 103,776 个 provider bins、24,109,655,424 bytes 做了 catalog 对照 SHA 全验；used-file-set SHA 为 `f4d978fe8b4db3d06e69ceb53da4c8a5cd6bdc61821cd4ad5d1a21b0207fcec5`。

## Dataset 与 scaler

`V5RawDataset` 返回：

- `values`: `(480,12)` float32；
- `available` / `missing`: `(480,12)` bool；
- `slow_values`: `(5,)` float32；
- `slow_available`: `(5,)` bool；
- effective-dated `industry_id`；
- pool-relative、industry、residual target 与 observed percentile；
- raw/formal/target observation masks、execution state、signal/symbol/entry/target identity；
- 全 population 元数据，包括 `minute_slot`。

未观察 target 的训练张量为零且 mask 为 false，`raw_target` 为 NaN；这防止 masked NaN 进入 loss，同时不把不可用监督伪装成真实标签。

Train scaler 使用 7,276,152 个 full population references 的可观测 feature cells，以及 6,874,262 个 observed Train targets。Scaler 文件同时绑定 materialization config、materialization manifest 和 dataset loader SHA；任何一个身份变化均 fail closed。

## 幂等、耗时与测试

| 操作 | 首次正式执行 | 幂等复跑 |
|---|---:|---:|
| Materialization | 35.13 s | 1.75 s |
| Train-only scaler fit | 134.35 s | 1.39 s |

两层均在同父目录 staging 完成后 atomic rename。正式输出已存在时，只有 config、代码、manifest、file set、文件大小和 SHA 全部一致才接受复用；不会重新扫描 Train 或重拟合 scaler。

验证结果：

- Ruff：data/materialize/prepare/tests PASS；
- V1--V5 cross-sectional regression：86 passed、2 skipped；
- 四分区 loader geometry、mask、raw/scaled component sum 和 no-April 边界均 PASS。

真实 DataLoader 额外使用 2 workers、完整单 signal batch 读取正式 Train dataset/scaler：1,387 rows、1,367 observed，输出 `(1387,480,12)` dynamic 与 `(1387,5)` slow，所有模型输入有限且 scaled component sum PASS；总耗时 13.20 s。该结果是接口正确性验收，不替代 8-GPU runtime profile。

## 训练层交接风险

每个 symbol 约需访问 46 个 provider mmap。Full-signal sampler 会随机化截面内股票，默认 `cache_capacity=8` 几乎没有跨 signal 命中，可能造成大量重复 mmap open。`vm.max_map_count=65530`，因此训练 runtime profile 应显式评估 cache 容量，但本数据阶段不替训练合同冻结该参数；禁止设置接近或超过单进程 mmap 上限的值。
