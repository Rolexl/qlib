# 实验命名规则

状态：`ABSOLUTE_RETURN_NAMING_ACTIVE / PHYSICAL_ROOTS_MIGRATED / LEGACY_PAYLOAD_IDENTITIES_PRESERVED`

## 正式前缀

- 绝对收益预测：`absolute_return_*`
- 横截面选股：`cross_sectional_*`

`Courage`只表示历史建议来源，不再进入正式实验名；`strict`不能说明研究目标，也不再用于新实验。

## 名称结构

```text
<route>_<single_change>_v<version>
```

示例：

- `absolute_return_direct_v1`
- `absolute_return_market_residual_v1`
- `absolute_return_pit_10_15_v1`
- `absolute_return_mse_v1`
- `cross_sectional_rank_loss_v1`

实验名只描述路线目标与本轮主要变量，不把日期、GPU数、seed、batch size或结果状态塞进名称；这些信息应进入配置和manifest。

## 历史名称

原 `courage_strict_*` 实验根目录已经实体迁移到 `absolute_return_*`。机器目录在 `experiment_catalog_v1.json` 中登记：

```text
id        = 新正式实验名
legacy_id = 原历史运行身份
```

历史manifest、checkpoint schema、冻结配置和证据正文里的旧字符串不批量改写，因为那会破坏SHA和来源真实性；这些字符串只能解释为 `legacy_id`。读取路径使用新根目录，讨论、计划和新文档使用新正式实验名。新训练不得再创建 `courage_strict_*` 实验身份。

完整物理映射见 [`PHYSICAL_MIGRATION_20260822.md`](PHYSICAL_MIGRATION_20260822.md)。

## 两条路线隔离

- `absolute_return_*`的正式输出是未来绝对毛收益，排序指标只作诊断或下游后处理。
- `cross_sectional_*`直接研究同一时刻股票之间的相对排序或选股目标。
- 两条路线可以共享只读数据合同和基础工具，但配置、模型、checkpoint、artifact、门禁和实验目录必须独立。
