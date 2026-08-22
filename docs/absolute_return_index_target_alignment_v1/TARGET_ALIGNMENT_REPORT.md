# Index Target Alignment Diagnostic V1

状态：`PASS_TARGET_ALIGNMENT_DIAGNOSTIC / FUTURE_INFORMATION_DIAGNOSTIC_ONLY`。

本诊断没有训练可部署模型。它用未来五个宽基指数的真实收益，检验现有“PIT池等权共同收益” target 是否能被这些指数代表；所有 target 均按各自 segment 截止时间重新执行成熟度屏蔽。

| Horizon | Valid Pearson | RMSE skill vs best no-info | 因成熟度排除的 Train/Valid 行 | Gate |
|--:|--:|--:|--:|:--|
| 240m | 0.9181 | +49.67% | 47 / 47 | PASS |
| 480m | 0.9018 | +45.83% | 94 / 94 | PASS |

结论：五个指数在事后能够很好解释市场共同收益，因此 target 定义与指数代理总体对齐。这里使用了未来指数收益，只回答“target 是否可被指数代表”，不证明 signal-time 可以预测该 target，也不能作为交易输入。

该结果仅授权下一项有界实验：使用 signal-time 已知的 31 通道历史输入，训练 240/480m 收益头和方向概率头。它不授权个股 residual、April 及以后数据、refit、策略或交易。
