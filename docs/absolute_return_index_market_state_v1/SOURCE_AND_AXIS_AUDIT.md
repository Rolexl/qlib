# Absolute Return Index Market State V1 — Source and Axis Audit

状态：`PASS_RESEARCH_INDEX_SOURCE_AND_AXIS / FORMAL_PRODUCTION_SOURCE_NOT_ADMITTED`。

本实验固定读取`2025-04-01—2026-03-31`，未读取April、May或June评测数据。五个原始文件由合同中的SHA-256逐文件锁定；供应商目录其余文件仍在上传，不进入本轮身份。

| 指数 | 交易日 | 原始行 | 14:59零成交占位 |
|:--|--:|--:|--:|
| 000001.SH | 242 | 58,322 | 242 |
| 000300.SH | 242 | 58,322 | 242 |
| 000852.SH | 242 | 58,322 | 242 |
| 000905.SH | 242 | 58,322 | 242 |
| 399001.SZ | 242 | 58,322 | 242 |

- 每日原始241行：09:30 auction + 240个窗口结束标签。
- 按`ACOT_MERGE_0930_INTO_0931_V2`合并09:30，再以`minute_window_end + 1 minute`暴露。
- 转换后五个指数均与既有58,080个provider `feature_ready_time`逐位一致。
- 无空值、重复时间、负成交量、非有限值或研究窗口内OHLC关系错误。
- 14:59价格保留；其零成交额只令当分钟成交额特征不可用，不污染后续滚动中位数。
- 每个指数构建`ret_1/5/20`、20分钟实现波动率和20分钟成交额对数偏离，共25项新增动态输入；叠加既有6项市场输入后共31通道。

边界：该供应商没有足够的provider-level provenance，因此只作为研究输入，不解释为正式生产行情源。
