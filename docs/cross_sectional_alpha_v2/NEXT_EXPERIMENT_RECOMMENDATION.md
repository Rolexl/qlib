# 横截面Alpha V2之后的有界建议

## 当前结论

停止V2，不扩展多horizon。V2的整体Rank IC在January/February/March均显著为正，但February的
Top10−Middle与Top20−Middle同时为负；这说明问题已经从“能否排序”收敛为“顶端候选能否跨状态稳定”。

## 下一步：冻结预测归因，不训练

在现有三个Development时间块上比较四种score：

1. 最终分数（行业头+个股残差头）；
2. 行业头；
3. 个股残差头；
4. 每个signal time、行业内对最终分数做中性化后的分数。

每种score固定报告Rank IC、decile单调性、Top10/Top20−Middle、Top10重叠率、行业/市值/换手率集中度，
重点定位February尾部翻转来自行业成分、残差头还是共同的tail欠学习。

## 后续判定

- 若残差或行业中性化score在三段都保持正tail spread：只训练一组120m V3，保持PIT、Feature、PatchTST、
  seed和时间切分不变，修改score合同和tail-aware loss。
- 若四种score都在February翻转：不再调网络/epoch/普通正则；转向真正新增的状态信息，或先做PIT条件化诊断。
- 任一新模型仍须先过January选择，再用同一冻结checkpoint过February/March；未通过不得扩展多horizon。

April及以后仍不读取；不执行refit、策略、回测、交易或推送。
