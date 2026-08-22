# V2 run_v3执行事件记录

正式结果来自`run_v3/training_120m`，从step 0完整运行至step 9898。

执行中保留两项非模型故障证据：

- 首次前台运行在step 3500后因工具会话中断导致一个DDP rank退出；其余rank被终止，目录完整改名为
  `training_120m_interrupted_step3500`，不得恢复或晋升。
- 第一次tmux启动继承旧server的`nofile=1024`，在step 0完整Valid读取时触发`Too many open files`；日志保留为
  `training_120m/launch_failure_nofile.log`。随后仅提升进程文件句柄软限制到`1048576`，未改变数据、模型、seed、
  优化参数或选择规则，并从step 0完整重跑。

正式checkpoint和manifest只来自后一轮完整运行。
