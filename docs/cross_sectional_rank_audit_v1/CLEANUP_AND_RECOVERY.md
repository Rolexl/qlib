# 历史清理与恢复记录

状态：`LEGACY_WORKSPACE_CLEANUP_COMPLETE_RECOVERABLE_ARCHIVES_VERIFIED`。

## 归档位置

外部归档根目录：

```text
/data2/lxl/workspace/datasets/.tmp/qlib_archives/
  cross_sectional_legacy_pre_cleanup_20260827/
```

| 归档 | 字节 | SHA-256 | 内容 |
|---|---:|---|---|
| `legacy_source_docs_tests.tar.zst` | 3,494,363 | `b2039cfa37bdccb90321bbccc96814e41da602919ae086adf75b1e9323a794e9` | V1--V4/V6 与 Courage 代码、文档、测试完整快照 |
| `legacy_generated_data_artifacts.tar.zst` | 4,259,311,874 | `5db69fcf219e82b0c6339972caa0a454220115db9ae99c663afc7c973da2be8d` | 历史生成数据、checkpoint、prediction、artifact |
| `legacy_cross_sectional_root_docs.tar.zst` | 13,778 | `b2815c385ba878013cdd4e646dd5cc92ff5fdc11624f2ebcae2689ba5c83f3c1` | 清理前 `docs/cross_sectional` 根文档 |
| `legacy_superseded_v8_rank_target_alias.tar.zst` | 26,241 | `c54f1dab51dd0c34de19b4f83a0937745b118e2f7514bcee7835bea32298f1db` | 被 V8A 正式身份取代的早期 rank-target alias |

所有归档均已通过 `zstd -t`，source/docs/tests 归档包含 478 个路径，generated data/artifacts 归档包含
813 个路径。清理未读取市场数据、未训练、未修改 V5--V8 冻结模型结果。

## 已从当前工作区移出的范围

- `docs/examples/tests` 下的 cross-sectional V1--V4、V6；
- V3/V4 数据与模型支线、V6 loss-alignment 实现；
- 旧 `courage_strict_*` docs/examples/tests/data/model；
- V1--V4/V6 生成数据与实验 artifacts；
- superseded `cross_sectional_alpha_v8_rank_target_120m` alias；
- 旧横截面 PR 描述与修复长报告。

## 当前保留范围

- V5 infrastructure-clean 数据/人口/执行语义；
- V5 自包含 backbone、模型几何与输入不变量；
- V7 当前 PIT、Feature、Label、dataset 与冻结结果；
- V8A--V8D objective、训练入口与标准评测；
- Rank-Ridge / Return-Ridge；
- 审计入口、统一评测标准与必要测试；
- 当前工作区不再保留或运行时依赖 V5 之前的 dataset/model primitives、旧对照预测或 provenance stub。

## 恢复方法

恢复前应在独立临时目录验证，不要直接覆盖当前工作区：

```bash
restore_dir=$(mktemp -d)
tar --zstd -xf \
  /data2/lxl/workspace/datasets/.tmp/qlib_archives/cross_sectional_legacy_pre_cleanup_20260827/legacy_source_docs_tests.tar.zst \
  -C "$restore_dir"
```

大型数据和 artifacts 同理使用 `legacy_generated_data_artifacts.tar.zst`。确认目标文件后再选择性恢复；禁止整包
覆盖当前主线。

## 可复现性边界

历史 V5 配置中的旧 comparator predictions 与此前完整 artifact 均已转入外部归档。当前配置仅保留同人口 Ridge；
如需复核历史支线，应在独立临时目录选择性恢复，不能把归档重新引入当前主线依赖。V5/V7/V8 当前代码、审计
manifest 和统一冻结评测均可从 V5 开始独立阅读。
