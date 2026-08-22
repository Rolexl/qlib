# 绝对收益实验物理命名迁移

状态：`PHYSICAL_ROOT_MIGRATION_COMPLETE / NO_COMPATIBILITY_ALIAS / LEGACY_PAYLOADS_PRESERVED`

## 映射

| legacy_id | 新实验根名 |
|---|---|
| `courage_strict_v1` | `absolute_return_direct_v1` |
| `courage_strict_v1_step_curve` | `absolute_return_step_curve_v1` |
| `courage_strict_v1_grouped_clocks` | `absolute_return_grouped_clocks_v1` |
| `courage_strict_continuous_v1` | `absolute_return_continuous_v1` |
| `courage_strict_continuous_v1_diagnostic_v1` | `absolute_return_diagnostic_v1` |
| `courage_strict_continuous_pit_10_15_v1` | `absolute_return_pit_10_15_v1` |
| `courage_strict_continuous_pit_10_15_source_semantics_v2` | `absolute_return_source_semantics_v2` |
| `courage_strict_continuous_pit_10_15_source_semantics_v2_mse_v1` | `absolute_return_mse_v1` |
| `courage_strict_v2_two_layer` | `absolute_return_market_residual_v1` |
| `courage_strict_v2_multirate` | `absolute_return_market_residual_multirate_v1` |

## 已迁移范围

- `docs/`：10个实验根目录；
- `artifacts/`：10个实验根目录；
- `data/`：direct与market-residual两个受治理数据根；
- `examples/`与`tests/`：6个实现族根目录；
- `qlib/contrib/data/`：2个数据包；
- `qlib/contrib/model/`：9个训练/模型模块；
- 内部Python模块文件、测试文件和配置文件名中的活动 `courage_strict` 前缀。

未创建旧名symlink或兼容目录。

## 不改写范围

历史manifest、checkpoint payload、冻结证据和受SHA约束的schema字符串仍可能包含legacy ID。目录移动不改变文件字节；批量改写这些内容反而会破坏审计真实性。遇到其中的旧路径时，按本表映射到新根目录，不得将其解释为仍有一条活动Courage路线。

本次迁移不授权训练、重新选模、读取新时间段、refit、策略、回测、交易或远端推送。

## 验收结果

- 六个迁移后测试根共 `127` 项测试全部通过；仅有一个既有 pandas `FutureWarning`。
- 机器目录共登记 `10` 个实验和 `4` 个内嵌诊断，检查的 `65` 个路径全部存在。
- 四份统一入口/命名文档中的 `24` 个本地链接全部可解析。
- 活动 Python、JSON、YAML、测试和入口代码中不存在指向旧 `courage_strict_*` 根目录的 import 或执行路径。
- 未创建旧名目录、symlink或其他兼容别名；历史数据catalog、manifest和冻结证据内的旧字符串仅作为原始身份保留。
