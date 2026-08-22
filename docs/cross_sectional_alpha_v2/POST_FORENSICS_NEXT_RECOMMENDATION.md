# V2冻结Score归因后的下一步

当前不训练120m V3。残差头和行业中性化最终分数均未通过三段tail稳定性门。

下一项只做冻结score诊断，预注册三个有限变体：

1. 每个signal time对log市值做截面线性中性化；
2. 对T-1换手率rank做截面线性中性化；
3. 同时对log市值、T-1换手率rank及二者交互做中性化。

仍只读取January/February/March，使用同一pool-relative目标、同一Top10/Top20 spread和5交易日block
bootstrap。若任一变体不能在三段同时获得正tail下界，就停止在当前Feature信息集上调整loss和网络，转向
新增PIT状态信息。若某一变体通过，才冻结一组同人口、同seed、同PatchTST容量的120m V3；V3应从结构上
约束行业共享输出，避免两个head不可辨识。

April及以后、训练、multi-horizon、refit、策略、回测、交易和推送均不在该诊断范围。
