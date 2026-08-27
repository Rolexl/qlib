# PR: self-contained cross-sectional rank V5+ research route

## Summary

This PR adds the current cross-sectional ranking research route starting at the
infrastructure-clean V5 baseline. It intentionally excludes the historical V1--V4
and stopped V6 branches, and it does not include absolute-return experiments.

The review path is:

```text
V5 infrastructure-clean baseline
  -> V7 PIT20 5%--10% candidate-mid80 universe
  -> same-population Rank/Return Ridge baselines
  -> V8A--V8D bounded objective study
  -> repository-wide rank evaluation contract
```

## What this PR establishes

- Full signal-time PIT population is frozen before outcome observability.
- Labels, pool/industry centers, percentiles and TopK identities are calculated
  without future-population conditioning.
- DDP uses global complete-signal objectives and one logical update per signal.
- Train/January boundaries are purged by target end time.
- Scalers are Train-only; checkpoints support exact resume.
- Every formal run records step-level Train/Valid curves and frozen inference data.
- Rank evaluation includes same-population Ridge, broad Rank IC, tail spreads,
  paired block bootstrap, point-forecast diagnostics and grouped stability checks.
- Rank source and Feature kernels are local to the rank route; no rank Python module
  imports an absolute-return experiment package.

## Frozen experiment contract

- Universe: latest 20 exchange sessions ending T-1, 20/20 valid free-float
  turnover observations; filter 5%--10%, then retain candidate-pool P10--P90.
- Frequency / stride / lookback / horizon: 1 minute / 5 minutes / 480 minutes /
  120 minutes.
- Model: hierarchical Tiny PatchTST, `d_model=64`, 2 encoder layers, 4 heads,
  dropout 0.1, approximately 160k parameters.
- Train: `[2025-07-01, 2026-01-05)` with target-end purge.
- January: checkpoint-selection Development; February/March: frozen transfer.
- Fail-closed unread boundary: `2026-04-01`.
- No refit, strategy, backtest or trading is included.

## Stage results

V5 closes the infrastructure bugs but retains a February tail failure. V7 changes
only the PIT rule; its PatchTST still lacks stable same-population Ridge increment.
V8A--V8D keep population, data, model capacity, seed, optimizer and time split fixed
while changing only the ranking objective.

| Model | Jan Rank IC / Top20 | Feb Rank IC / Top20 | Mar Rank IC / Top20 |
|---|---:|---:|---:|
| Rank-Ridge | 0.0630 / +2.07 bp | 0.0466 / +4.25 bp | 0.0379 / +4.97 bp |
| V8A percentile Huber | 0.0570 / +8.10 bp | 0.0196 / -3.77 bp | 0.0130 / -3.62 bp |
| V8B listwise CE | 0.0383 / +7.76 bp | 0.0319 / -6.11 bp | 0.0077 / +3.17 bp |
| V8C Soft-Spearman | 0.0395 / -0.15 bp | 0.0188 / -0.53 bp | 0.0529 / +4.87 bp |
| V8D LambdaRank | 0.0330 / +5.93 bp | -0.0084 / -1.20 bp | 0.0143 / +5.75 bp |

The scientific result is negative but useful: current OHLCVA contains transferable
low-dimensional broad-ranking information, while none of the four PatchTST
objectives provides stable nonlinear increment over Rank-Ridge or stable Top20 tail
selection. The next active variable should be genuinely new PIT information or an
explicit time-varying state, not a fifth ranking loss.

## Review guide

Start at:

- `docs/cross_sectional_rank_audit_v1/README.md`
- `docs/cross_sectional_rank_audit_v1/CODE_MAP.md`
- `docs/cross_sectional_rank_audit_v1/SYSTEM_CONTRACT.md`
- `docs/cross_sectional_rank_audit_v1/EXPERIMENT_RESULTS.md`
- `docs/cross_sectional_rank_audit_v1/KNOWN_LIMITATIONS.md`

The machine audit manifest fixes the authoritative review surface and SHA-256
identities.

## Verification

```text
127 passed, 8 skipped
git diff --check: PASS
direct absolute-return Python imports in rank surface: 0
```

Skipped tests require optional CUDA/NCCL/runtime resources; CPU/Gloo DDP objective
equivalence and exact-resume tests pass.
