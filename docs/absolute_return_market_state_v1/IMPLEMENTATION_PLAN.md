# Absolute Return Market State V1 实施合同

状态：`CONTRACT_FROZEN / ROLLING_ORIGIN_MARKET_GATE_ONLY / STOCK_TRAINING_FORBIDDEN_BEFORE_PASS`

本实验先验证同一PIT池未来共同收益是否可以被signal-time可见的市场序列稳定预测。它不重复训练个股PatchTST，也不把横截面排序改成产品目标。

三个rolling origin分别使用截至当期之前的数据训练，在January、February、March上验证，避免拿已经进入训练的数据伪装成跨期证据。每个origin从头拟合scaler、Ridge和市场PatchTST，不继承V2 checkpoint。

门禁与机器合同以[`contract_v1.json`](../../examples/absolute_return_market_state_v1/contract_v1.json)为准。任一市场门失败即停止，不执行状态标准化残差训练。

外部宽基指数/ETF/期货数据未进入本轮：本地源没有这些历史分钟文件，Tushare未配置分钟权限Token，AKShare/东方财富链路受当前代理限制。该事实不会用同源派生特征冒充独立信息。
