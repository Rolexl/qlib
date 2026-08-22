# Cross-sectional Alpha V1 Baseline Report

Decision: `FAIL_BASELINE_SIGNAL_DISCOVERY`

Selected Ridge alpha: `0.01` on January Valid daily Rank IC.

| Segment | Estimator | Daily Rank IC | Top10-Middle | Top10 absolute | RMSE | BAcc |
|---|---|---:|---:|---:|---:|---:|
| select_valid | zero_prediction | N/A | N/A | N/A | 0.019272 | 0.500000 |
| select_valid | train_mean | N/A | N/A | N/A | 0.019216 | 0.500000 |
| select_valid | train_median | N/A | N/A | N/A | 0.019272 | 0.500000 |
| select_valid | stock_ret_5_momentum | -0.014044 | -0.001865 | -0.000441 | 0.019982 | 0.492393 |
| select_valid | stock_ret_5_reversal | 0.014044 | -0.000818 | 0.000601 | 0.019769 | 0.500982 |
| select_valid | streaming_Ridge | 0.077750 | 0.000467 | 0.001750 | 0.019211 | 0.519141 |
| february | zero_prediction | N/A | N/A | N/A | 0.016362 | 0.500000 |
| february | train_mean | N/A | N/A | N/A | 0.016336 | 0.500000 |
| february | train_median | N/A | N/A | N/A | 0.016362 | 0.500000 |
| february | stock_ret_5_momentum | -0.017622 | -0.001454 | -0.000316 | 0.016947 | 0.492168 |
| february | stock_ret_5_reversal | 0.017622 | -0.000500 | 0.000636 | 0.016799 | 0.504660 |
| february | streaming_Ridge | 0.082638 | 0.000481 | 0.001782 | 0.016305 | 0.515383 |
| march | zero_prediction | N/A | N/A | N/A | 0.017926 | 0.500000 |
| march | train_mean | N/A | N/A | N/A | 0.017928 | 0.500000 |
| march | train_median | N/A | N/A | N/A | 0.017926 | 0.500000 |
| march | stock_ret_5_momentum | -0.013605 | -0.001796 | -0.004041 | 0.018693 | 0.490842 |
| march | stock_ret_5_reversal | 0.013605 | -0.001018 | -0.003268 | 0.018456 | 0.499474 |
| march | streaming_Ridge | 0.058353 | -0.000833 | -0.002753 | 0.017900 | 0.516861 |

ACC/BAcc/MCC are diagnostics for pool-relative direction, not stock absolute direction.
No data at or after 2026-04-01 were read.
