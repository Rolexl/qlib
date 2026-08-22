# Absolute Return Direct V1 April Development Replay — Block Resolved

日期：2026-08-19（Asia/Shanghai）
原状态：`BLOCKED_BEFORE_APRIL_DATA_MATERIALIZATION`
解决日期：2026-08-20（Asia/Shanghai）
当前结果：`REPLAY_FAIL`。已通过独立 April PIT source extension 建立 replay 数据闭包；结果见
[APRIL_DEVELOPMENT_REPLAY_REPORT_20260820.md](../../artifacts/absolute_return_direct_v1/april_development_replay/APRIL_DEVELOPMENT_REPLAY_REPORT_20260820.md)。

## 已完成且冻结的前置条件

- March Valid 诊断和预注册 replay 规则已写入
  [VALID_DECISION_20260819.md](VALID_DECISION_20260819.md)。
- 未重新训练、未选择新 checkpoint、未修改 frozen V1 模型、特征、Label、PIT、scaler 或 loss。
- April provider、prediction、metric 和冻结诊断均已独立生成并完成 hash/边界验证；没有覆盖 March provider。

## 阻断原因

现有 project-owned C3 Label、C4 feature sequence 与 Qlib provider 都以 `2026-04-01` 为右开
边界。更关键的是，项目内 `normalized_daily`、`effective_dated_status`、`daily_industry` 三份
PIT source fact 的最后 session 都是 **2026-03-31**。因此即使 raw-minute snapshot 可以覆盖 April，
也无法在 `[2026-04-01, 2026-05-01)` 合法形成 April 的换手率成员、T-1 status、有效行业和慢变量。

`full_calendar` 本身含有 April 的 21 个公开 session；这不足以解除阻断。它只能生成时钟，不能替代
daily/status/industry 的 April source fact。将 3 月的这些值向前填充会违反 PIT；从 5 月倒填又会
泄漏未来信息。

只读检索外部 vendor dataset 后，可将 April 有界日频事实导入项目 source identity。行业没有采用任何
后续快照，而是严格沿用截至 2026-03-31 已知的有效行业分类；状态则通过 CNInfo 的 April 有界终止上市
公告快照补齐，并复用 V1 status kernel，ST 与 unknown risk 均 fail-closed。

不能仅补写 April axis 后继续：仍必须先引入并冻结 April 的 date-bounded daily/status/industry source
closure，再形成独立的 membership、Label、feature sequence 与 Qlib provider identity。若未完成这些
输入身份与边界检查，使用 epoch 1 推理会把未审计的 April 数据与 frozen March 结果混在一起。

## May / June 边界

- May：未生成、未物化、未用于模型训练或推理；继续 `reserved`。
- June：未读取、未生成、未用于模型训练或推理；继续 `sealed`。

边界审计注记：为确认是否能形成 April membership，曾对既有 project-owned
`scope`、`normalized_daily`、`normalized_status` 与 `official_axis` 执行一次只读的 in-memory
feasibility probe。它没有读取 raw-minute 文件、没有写出任何 April 数据或结果；但该 probe 的
Parquet 读取尚不是未来 April pipeline 所要求的 date-bounded read closure。因此不把它当作
“April replay 已开始”，也不把它作为 May no-read 的独立证明；后续任何 replay 必须先以
date-bounded scan 和明确的 access log 重新建立边界证据。

## 继续所需的最小新合同

1. 项目内导入并 hash 固定 April 的 `normalized_daily`、`effective_dated_status` 与
   `daily_industry`；其 available-time/PIT 语义必须与 V1 现有 source fact 相同，且不得含 May；
2. 一个只覆盖 April session 的 official axis，明确右开边界为 `2026-05-01`，不得包含 May
   minute row；
3. 一个日期有界的 April source closure：membership 的 T-1 输入只到 2026-03-31，minute bar、
   industry 和 status 读取严格为 `< 2026-05-01`；
4. 独立的 April C3/C4/QLib provider 身份和 SHA catalog；不得覆盖 March provider；
5. 复用 epoch 1 checkpoint 与 Train scaler 的 inference-only authorization，明确禁止 optimizer、
   fit scaler、checkpoint selection 和任何训练调用；
6. provider 通过 timing/PIT/label parity 后，才可以运行预注册的 replay diagnostics。

以上合同已经以独立 source extension、isolated provider 和 frozen epoch-1 inference 实现。最初未含
官方 April 状态快照的临时 extension/推理产物已隔离，不作为结论；本文件及链接报告仅指向补齐 CNInfo
快照后的最终 replay。provider 含 1,187,328 条 April 样本、1,439 只股票、26 个 session，目录闭包为
`[2026-04-01, 2026-05-01)`。

最终 April 的核心 long-horizon 结果均未通过预注册 replay 条件：H120 Rank IC `-0.016564`、D10-D1
`-0.001377`；H240 为 `-0.007905`、`-0.001783`；H480 为 `-0.043565`、`-0.006993`。因此不能因 March
Valid 的候选信号推进模型；April result 仍只是 Development replay，不是最终考试。
