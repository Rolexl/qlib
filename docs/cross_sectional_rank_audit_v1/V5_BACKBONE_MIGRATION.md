# V5 backbone 自包含迁移

状态：`V5_BACKBONE_MIGRATION_EXACT_EQUIVALENCE_VERIFIED`。

为解除当前路线对 V5 以前版本的运行时依赖，原共享 `HierarchicalTinyPatchTST` 的模型几何、初始化、输入检查和
forward 实现已迁入：

[`cross_sectional_alpha_v5_backbone.py`](../../qlib/contrib/model/cross_sectional_alpha_v5_backbone.py)

模型所需的 `LOOKBACK`、动态 Feature 和慢 Feature 几何直接来自 V5 infrastructure-clean dataset。V5 execution、
V7 和 V8A--D 训练入口均只引用 V5 namespace。

删除旧实现前，在相同进程中用固定 seed 和同一批合法输入完成一次性迁移检查：

| 检查项 | 结果 |
|---|---|
| state-dict key 集合及顺序 | 完全一致 |
| 可训练参数量 | `157,922 = 157,922` |
| forward 最大绝对差 | `0` |
| 输入梯度最大绝对差 | `0` |
| 每个参数梯度最大绝对差 | `0` |

该检查证明代码搬迁没有改变当时模型的数值语义。它不是一次新训练，也不追溯修改任何冻结 checkpoint、预测、指标或
正式 verdict。旧源文件及其原始 SHA 仍可从
`/data2/lxl/workspace/datasets/.tmp/qlib_archives/cross_sectional_legacy_pre_cleanup_20260827/`
选择性恢复。

当前仓库测试继续固定 V5 backbone 的张量几何、参数量、输出形状、反向传播和异常输入 fail-closed 行为，防止未来
无意漂移。
