# Stable Cross-sectional Checkpoint Selector 合同

状态：`FROZEN_FOR_FUTURE_CROSS_SECTIONAL_TRAINING_NOT_RETROACTIVE_TO_V8`。

本合同把宽截面 checkpoint selection 与最终 Top-tail 晋级门分离。V8A–V8D 的原始
Tail-first selector、best checkpoint 和正式结论保持不变；本规则不得追溯覆盖它们。

## 规则

每个 validation step 只使用固定 January Select-valid：

1. 按交易日顺序划分4个连续日期块；20个交易日对应每块5日；
2. eligibility 要求整体日均 Rank IC 大于0，且至少3/4日期块的日均 Rank IC 大于0；
3. `Top20−Middle` 整体均值必须不小于0，但不参与最大化；
4. 对合格 checkpoint 计算

   \[
   S=\operatorname{Median}(IC_b)-0.5\operatorname{MAD}(IC_b)
   \]

5. 对4个日期块执行全部 `4^4=256` 种有放回重采样，精确计算 `S` 的标准误；
6. 先找到 `S` 最大的checkpoint，再在 `S_best−SE_best` 以上的候选中选择最早step；
7. Top10只报告，不参与selector；任何gate无合格checkpoint时输出
   `NO_SELECTABLE_CHECKPOINT`，禁止fallback。

## 后续训练的强制产物

每个validation step除既有月度汇总外，还必须保存：

- 每个交易日的Rank IC与Top20−Middle；
- 4个连续日期块的指标；
- eligibility、robust score、精确重采样标准误与near-best身份；
- 该step的可恢复checkpoint，或采用有身份校验的checkpoint retention策略，确保最终候选可重放；
- Stable-Rank selector结果和独立的Top-tail晋级结果。

February/March不得参与checkpoint选择。Top-tail晋级仍要求冻结模型在预注册时间块保持正向；
Stable-Rank选中不等于模型获得最终晋级资格。
