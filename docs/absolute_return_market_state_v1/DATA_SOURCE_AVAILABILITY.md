# 市场状态外部数据可得性审计

状态：`NO_LOCAL_INDEX_ETF_FUTURES_MINUTE_HISTORY / NO_USABLE_REMOTE_ACCESS / EXISTING_SIX_CAUSAL_AGGREGATES_ONLY`

## 本地源

- Xianyu三个快照仅含`stock_1min`等个股目录；未发现`000300.SH/000905.SH/000852.SH`指数、宽基ETF或股指期货历史分钟文件。
- `000852.SZ/000905.SZ/000001.SZ`是深圳股票代码，不能冒充中证1000、中证500或上证指数。
- 受治理Qlib provider只含已接受个股与由其构造的特征，没有独立指数、ETF或期货分钟通道。

## 远端源

- 当前环境未配置Tushare分钟权限Token；历史指数分钟接口需单独权限。
- AKShare/东方财富请求在当前代理链路上失败；其1分钟接口本身也只请求近5日，不覆盖本实验训练期。
- BaoStock安装请求因当前外网链路长时间无响应而取消；没有下载、写入或接受任何远端行情字节。

## 本轮决策

不伪造“新增市场信息”。`absolute_return_market_state_v1`只用V2已接受的六项signal-time市场聚合做rolling-origin因果门。首个January origin失败后即停止。若继续绝对收益路线，必须先建立新的、版本化、PIT可审计的指数/ETF/股指期货分钟数据合同。
