# 绝对收益预测路线总入口

状态：`ABSOLUTE_RETURN_ROUTE_CLASSIFIED / INDEX_CALIBRATED_240_480_V1_TERMINAL_FAIL / RESIDUAL_TRAINING_NOT_AUTHORIZED`

本目录是仓库内全部“未来绝对毛收益预测”实验的统一入口。正式实验名统一使用 `absolute_return_*`；原 `courage_strict_*` 名称降级为 `legacy_id`。实验根目录与活动代码入口已经实体迁移到新名称；历史manifest、checkpoint schema和冻结证据中的旧字符串保留为provenance，不改写实验结果或历史终局。

本路线的产品输出是每只股票、每个 horizon 的未来绝对毛收益预测。ACC、AUC、Rank IC、分位数组合收益和横截面 spread 都可以用于诊断或后处理，但不把训练目标改写成纯横截面选股。

机器可读目录见 [`experiment_catalog_v1.json`](experiment_catalog_v1.json)。

命名规则见 [`NAMING_POLICY.md`](NAMING_POLICY.md)。

## 1. 路线边界

- 绝对收益路线：预测 `R_i(t,h)`，或先预测 `R_market(t,h)` 与 `R_residual_i(t,h)`，再相加恢复 `R_i(t,h)`。
- 横截面路线：直接优化同一时刻股票之间的排序、相对收益或选股目标；不纳入本目录。
- 历史报告中的 Rank IC、D10-D1 和 sector-neutral 指标只是绝对收益实验的诊断证据，不因此把实验归入横截面路线。
- 已执行的有界`absolute_return_market_state_v1`在首个rolling origin终止；该结果不授权继续训练残差、读取新时间段、refit、策略、回测、交易或远端推送。

## 2. 实验分类

### A. 直接绝对收益基准

| 实验 | 作用 | 主要结论 | 入口 |
|---|---|---|---|
| `absolute_return_direct_v1` | 原始共享 PatchTST、七个绝对收益头 | 建立冻结 Label、Feature、PIT、模型和评测基线 | [V1 状态](../absolute_return_direct_v1/IMPLEMENTATION_STATUS.md) |
| `absolute_return_continuous_v1` | 连续 step 训练与 January—March 冻结迁移 | 绝对收益 RMSE skill 不稳定；中长周期主要保留排序信息 | [跨月评测](../absolute_return_continuous_v1/FROZEN_ORIGIN1_TEMPORAL_TRANSFER_EVALUATION.md) |

`absolute_return_continuous_v1` 是当前绝对收益诊断的主要参照身份；其历史运行身份为 `courage_strict_continuous_v1`，不代表已经通过产品门槛。

### B. 训练过程与评测基础设施诊断

| 实验 | 改动 | 结论 | 入口 |
|---|---|---|---|
| `absolute_return_step_curve_v1` | 在 V1 内增加 step 级验证和 checkpoint | 最佳点约在 step 2000；epoch 末选择错过较好状态，但不能解决目标/信息问题 | [结果](../absolute_return_step_curve_v1/RESULT.md) |
| `absolute_return_grouped_clocks_v1` | 5–60 / 120 / 240–480 分组训练时钟 | 不同 horizon 学习速度不同；分组时钟没有解决跨月失败 | [训练与评测](../absolute_return_grouped_clocks_v1/TRAINING_AND_EVALUATION_REPORT.md) |
| `absolute_return_diagnostic_v1` | 每 250 step 记录逐头 loss、预测分布和固定 Valid | 基线门仍失败；补齐日志没有改变模型有效性结论 | [诊断复训](../absolute_return_diagnostic_v1/TRAINING_AND_DIAGNOSTIC_REPORT.md) |

仓库级训练产物规则仍以 [TRAINING_ARTIFACT_POLICY.md](../TRAINING_ARTIFACT_POLICY.md) 为准。

### C. 股票池、数据语义与 Loss 对照

| 实验 | 单变量改动 | 结论 | 入口 |
|---|---|---|---|
| `absolute_return_pit_10_15_v1` | PIT 换手率池由 5%–15% 缩为 10%–15% | 没有胜过同人口 5%–15% 模型 | [训练报告](../absolute_return_pit_10_15_v1/TRAINING_REPORT.md) |
| `absolute_return_source_semantics_v2` | 修复状态/开盘集合竞价等 source semantics | 与修复前指标近似持平；原始价格不是首要失败原因 | [训练对照](../absolute_return_source_semantics_v2/TRAINING_AND_COMPARISON_REPORT.md) |
| `absolute_return_mse_v1` | 同数据、同 seed 下 MSE 对照 Huber | RMSE 略改善但 zero skill 仍约为零/负，方向和排序变弱 | [Loss 对照](../absolute_return_mse_v1/TRAINING_AND_HUBER_COMPARISON_REPORT.md) |

原始行情多源抽查、PIT池审计、Label复算、小样本过拟合和 shuffled-label null distribution 属于本路线的支持性审计，不是独立产品模型：

- [原始行情多源审计](../absolute_return_pit_10_15_v1/RAW_SOURCE_MULTISOURCE_AUDIT_20260821.md)
- [PIT池审计](../absolute_return_continuous_v1/PIT_POOL_AUDIT_20260821.md)
- [三项 sanity check](../absolute_return_continuous_v1/SANITY_CHECK_REPORT.md)
- [shuffled-label null distribution](../absolute_return_continuous_v1/SANITY_NULL_DISTRIBUTION_REPORT.md)
- [March 漂移诊断](../absolute_return_continuous_v1/MARCH_DRIFT_DIAGNOSTIC_CLOSURE.md)

### D. 市场共同收益与个股残差分解

| 实验 | 结构 | 结论 | 入口 |
|---|---|---|---|
| `absolute_return_market_residual_v1` | `Market + Stock Excess = Raw Return` 联合训练 | 合同与重构审计通过；Market loader 每个股票 epoch 约循环 1210 次，最终 April replay 失败 | [V2 状态](../absolute_return_market_residual_v1/IMPLEMENTATION_STATUS.md) |
| `absolute_return_market_residual_multirate_v1` | Market 与 residual 使用独立训练时钟 | 修复 Market 过度循环并显著改善误差，但 April 绝对收益仍未胜 zero，residual 排序翻负 | [稳定性报告](../absolute_return_market_residual_multirate_v1/TRAINING_AND_STABILITY_REPORT.md) |
| `absolute_return_market_state_v1` | 三个rolling origin预注册的市场共同收益门；首个FAIL即停止 | January相对最佳无信息基线平均skill `-0.224%`、仅`2/7`为正，按合同未运行后续origin或个股残差训练 | [市场门报告](../absolute_return_market_state_v1/MARKET_STATE_GATE_REPORT.md) |
| `absolute_return_index_market_state_v1` | 在相同市场共同收益门中新增上证、深证、沪深300、中证500和中证1000分钟序列 | January平均skill相对无信息为`-0.0123%`、`3/7`为正；240/480m排序改善但整体门仍FAIL | [指数市场门报告](../absolute_return_index_market_state_v1/MARKET_STATE_GATE_REPORT.md) |
| `absolute_return_index_target_alignment_v1` | 用未来五指数收益做不可部署的 target 对齐诊断，并修复 split-local maturity | 240/480m Pearson 为`0.918/0.902`，证明指数可代表共同收益；不证明 signal-time 可预测 | [对齐诊断](../absolute_return_index_target_alignment_v1/TARGET_ALIGNMENT_REPORT.md) |
| `absolute_return_index_calibrated_240_480_v1` | 四段时间切分；240/480m收益头 + 概率头；Calibration只拟合仿射与方向阈值 | January校准后skill为`-2.77%/-4.77%`、BAcc为`50.00%/47.81%`，首个origin终止 | [修正后门禁报告](../absolute_return_index_calibrated_240_480_v1/MARKET_STATE_GATE_REPORT.md) |
| `absolute_return_market_feature_rebuild_v1` | 31通道控制组、+ETF 46通道、+PIT行业状态54通道配对训练 | 240m raw信息改善，但480m RMSE与跨期校准失败，市场支路终止 | [市场Feature重建](../absolute_return_market_feature_rebuild_v1/MARKET_FEATURE_REBUILD_REPORT.md) |
| `absolute_return_residual_feature_rebuild_v1` | 独立预测240/480m个股残差；stock/market双encoder | 绝对残差RMSE未胜zero/Ridge，但日横截面Rank IC约0.078；不获准与市场支路相加 | [残差Feature重建](../absolute_return_residual_feature_rebuild_v1/RESIDUAL_FEATURE_REBUILD_REPORT.md) |
| `absolute_return_state_baseline_v1` | 不训练 PatchTST，用六状态历史基准修正冻结预测 | February改善、January/March退化，因果状态估计器失败 | [状态基准诊断](../absolute_return_continuous_v1/STATE_BASELINE_DIAGNOSTIC_V1.md) |
| `absolute_return_state_oracle_attribution_v2` | 用 oracle 共同收益替换做归因，不作为可部署模型 | 证明共同市场误差重要，但不证明 signal-time 可预测 | [Oracle归因](../absolute_return_continuous_v1/STATE_BASELINE_ATTRIBUTION_V2.md) |

这一类实验已经回答：分解恒等式和实现路径成立，旧 V2 的训练时钟确有缺陷，但当前市场状态估计和个股 residual 都没有获得稳定跨期证据。

## 3. 继承关系

```text
absolute_return_direct_v1
├── absolute_return_step_curve_v1
├── absolute_return_grouped_clocks_v1
├── absolute_return_continuous_v1
│   ├── absolute_return_diagnostic_v1
│   ├── absolute_return_pit_10_15_v1
│   │   └── absolute_return_source_semantics_v2
│   │       └── absolute_return_mse_v1
│   ├── absolute_return_state_baseline_v1
│   └── absolute_return_state_oracle_attribution_v2
└── absolute_return_market_residual_v1
    ├── absolute_return_market_residual_multirate_v1
    └── absolute_return_market_state_v1
        └── absolute_return_index_market_state_v1
            ├── absolute_return_index_target_alignment_v1
            └── absolute_return_index_calibrated_240_480_v1
```

## 4. 当前统一判断

1. 数据、Label公式、mask、优化器和模型记忆能力没有发现足以解释全部失败的明显实现错误。
2. 缩小到10%–15% PIT、修复source semantics、替换Huber为MSE、改变checkpoint粒度或分组训练时钟，都没有让绝对收益预测稳定通过简单基线。
3. Oracle归因表明市场共同收益误差很重要；V2 Multi-rate表明市场分支可以学习到一部分中长周期信息。
4. 现有因果市场状态估计仍不稳定，个股residual还存在显著跨月因子payoff翻转。
5. 后续绝对收益研究应继承V2的target/overlay/reconstruction审计和Multi-rate独立时钟，但不得直接继承失败checkpoint或把March单月最优当作稳定证据。
6. 复核发现`absolute_return_index_market_state_v1`缺少 split-local target maturity，其旧 rolling-origin数值已被单独声明失效；原始指数源与分钟轴审计仍有效。
7. 修正后的 target 对齐诊断证明五指数能够代表共同收益，但 signal-time 模型在相邻负收益时间块与 January 正收益状态间发生映射翻转。240/480m 校准后 skill、概率 BAcc 和 day-block 稳健性均失败，因此状态标准化个股残差仍不获准启动。
8. 后续经用户新授权，市场与残差改为两个独立支路。新增ETF和PIT行业状态仍未让市场支路通过；残差支路只表现出横截面排序能力，绝对幅度仍未胜简单基线，因此没有执行两支路重组。完整Feature合同与结论见 [双支路结果](FEATURE_BRANCH_RESULT_20260822.md)。

## 5. 路径管理规则

- 新绝对收益实验必须使用 `absolute_return_<single_change>_vN`，并登记到 `experiment_catalog_v1.json`。
- 文档放在 `docs/<experiment_id>/`，artifact放在 `artifacts/<experiment_id>/`，入口放在 `examples/<experiment_id>/`，测试放在 `tests/<experiment_id>/`。
- 既有artifact、data、docs、examples、tests和活动模块已经迁移到新根目录；文件内容中的冻结schema与旧ID不作伪造式改写。
- 迁移后的历史manifest若记录旧绝对路径，必须通过 [`PHYSICAL_MIGRATION_20260822.md`](PHYSICAL_MIGRATION_20260822.md) 的映射解释，不得据此创建旧名兼容目录。
- 不把横截面路线代码放进这些实验目录；横截面路线统一使用 `cross_sectional_<single_change>_vN`。

## 6. 当前新增信息源阶段

`absolute_return_external_market_state_probe_v1` 已完成公开 ETF 1 分钟快照的固定下载与源审计，尚未
启动训练。`510050/510300/510500` 在目标研究窗口覆盖完整，且可按既有 09:30 auction merge 规则
逐位映射到 240 分钟官方轴；但由于上游未披露 provider-level provenance，也未提供独立多源交叉
确认，该数据只获准用于零成本研究探针，不作为正式受治理行情源。

- [ETF源审计](../absolute_return_external_market_state_probe_v1/SOURCE_AUDIT_REPORT.md)

后续取得的五个宽基指数分钟数据已完成哈希冻结和240分钟轴映射。原实验的源与轴审计仍通过，但其 rolling-origin target maturity 有缺陷；修正后的`absolute_return_index_calibrated_240_480_v1`在首个January origin失败，按合同未继续February/March。

- [指数源与分钟轴审计](../absolute_return_index_market_state_v1/SOURCE_AND_AXIS_AUDIT.md)
- [指数市场门报告](../absolute_return_index_market_state_v1/MARKET_STATE_GATE_REPORT.md)
- [旧结果的maturity失效说明](../absolute_return_index_market_state_v1/SEGMENT_MATURITY_SUPERSESSION.md)
- [修正后240/480m门禁报告](../absolute_return_index_calibrated_240_480_v1/MARKET_STATE_GATE_REPORT.md)
