# V8A–V8D Stable-Rank Checkpoint Selector 冻结审计

状态：`READ_ONLY_PARTIAL_SELECTOR_AUDIT_COMPLETE_FORMAL_V8_UNCHANGED`。

本审计只读取V8A–V8D既有的January `loss_curve.json`和原best checkpoint逐日指标；
optimizer updates为0，未读取February及以后数据，也未重新选择或覆盖任何正式checkpoint。

## 结论

原Tail-first selector确实对Objective Study引入了明显的January Top20峰值偏好。按现有整月
汇总指标做不具正式选择效力的代理检查时，V8A、V8B、V8D的Rank IC优先候选分别从原
step `2250/1250/250`移到`1500/5250/1500`；V8C则没有任何一个validation step同时满足
`Rank IC>0`和`Top20−Middle>=0`。

原best checkpoint的4个连续5日块审计表明，V8A、V8B、V8D通过Stable-Rank gate；V8C的
4/4块Rank IC均为正，但整体Top20为`−0.15 bp`，因此在新规则下应为
`NO_SELECTABLE_CHECKPOINT`，而不是继续选“最不负”的step 250。

这验证了训练目标与selector需要分离：V8C后续Rank IC最高达到`0.07178`，但Top20下降到
`−4.12 bp`，说明Soft-Spearman真实改善了宽排序，同时持续牺牲最高分区域。

## 原best的Stable-Rank gate

| 版本 | 原best | 整体Rank IC | 正Rank块 | 稳健Rank分数 | 整体Top20 | 新gate |
|---|---:|---:|---:|---:|---:|---|
| V8A | 2250 | 0.05696 | 4/4 | 0.03692 | +8.10 bp | PASS |
| V8B | 1250 | 0.03832 | 4/4 | 0.02211 | +7.76 bp | PASS |
| V8C | 250 | 0.03946 | 4/4 | 0.03070 | −0.15 bp | FAIL_TOP20_GUARDRAIL |
| V8D | 250 | 0.03295 | 4/4 | 0.02308 | +5.93 bp | PASS |

稳健Rank分数为：

\[
S=\operatorname{Median}(IC_b)-0.5\operatorname{MAD}(IC_b)
\]

这里只能判断原best是否通过新gate，不能证明它是全部历史checkpoint中的Stable-Rank最优解。

## 整月汇总代理候选

| 版本 | 原Tail-first | Rank IC优先且Top20非负的代理候选 | 代理候选Top20 | 中间权重可用 |
|---|---|---|---:|---|
| V8A | step2250，IC 0.05696 | step1500，IC 0.06216 | +5.32 bp | 否 |
| V8B | step1250，IC 0.03832 | step5250，IC 0.05168 | +0.50 bp | 否 |
| V8C | step250，IC 0.03946 | 无 | — | — |
| V8D | step250，IC 0.03295 | step1500，IC 0.05702 | +1.11 bp | 否 |

该表不是正式Stable-Rank重选：它没有每个step的4块逐日稳定性，也没有对代理step执行冻结
February/March迁移。它只用于证明两种selector可能选择不同的训练阶段。

![V8 checkpoint selector curves](V8_CHECKPOINT_SELECTOR_CURVES.png)

联合曲线显示：

- V8A在step 2250出现孤立的Top20峰值，此后Top10/Top20快速转负；
- V8B的Rank IC总体继续上升，但Top-tail高方差、反复换向；
- V8C的Rank IC快速升至约0.07并保持，而所有24个validation step的Top20都为负；
- V8D的Top20峰值出现在第一次验证，宽Rank IC继续改善时Top-tail大多转负。

## 为什么不能完成“无训练完整重选”

历史产物只保存：

- 每250步的整月汇总指标；
- 原Tail-first `best.pt`；
- 终点`latest.pt`；
- 原best的完整January/February/March预测。

没有保存每个中间step的逐日预测、逐日指标或模型权重。因此无法真实计算所有checkpoint的
4-block robust score，也无法加载step 1500/5250等候选做冻结迁移。利用相邻权重插值、根据
February/March反向选择或伪造逐日指标均被禁止。

完整重选只能通过确定性重放训练产生；本次没有这样做，因为那将不再是建议中的“只读、无训练
诊断”。正式V8结论继续保持不变。

## 后续规则

未来新的横截面正式训练采用[Stable Selector合同](STABLE_SELECTOR_CONTRACT.md)：

1. 3/4连续日期块Rank IC为正；
2. 整体Rank IC大于0；
3. 整体Top20不小于0，仅作guardrail；
4. 最大化稳健Rank分数；
5. 使用全部4^4块重采样得到的one-SE范围，并选择其中最早step；
6. 无合格checkpoint时禁止fallback；
7. 每个validation step必须保留逐日指标与可恢复的候选模型状态。

实现位于
`qlib/contrib/data/cross_sectional_alpha_v8_objective_study/stable_selector.py`，对应测试为
`tests/cross_sectional_alpha_v8_objective_study/test_stable_selector.py`。

## 机器可读产物与边界

- [aggregate_selector_proxy_candidates.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/stable_selector_audit_v1/aggregate_selector_proxy_candidates.csv)
- [original_best_block_metrics.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/stable_selector_audit_v1/original_best_block_metrics.csv)
- [original_best_stable_gate.csv](../../artifacts/cross_sectional_alpha_v8_objective_study/stable_selector_audit_v1/original_best_stable_gate.csv)
- [manifest.json](../../artifacts/cross_sectional_alpha_v8_objective_study/stable_selector_audit_v1/manifest.json)

本审计未读取February、March或April数据；未训练、重新选checkpoint、调参、refit、策略、回测、
交易或远端推送。
