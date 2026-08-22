# Rolexl Qlib fork: Absolute Return / Cross-Sectional Isolation

This repository is the implementation workspace for the `absolute_return_*` research route. Cross-sectional work
must use the independent `cross_sectional_*` namespace.
The upstream framework remote is `https://github.com/microsoft/qlib.git`; the maintained fork remote is
`https://github.com/Rolexl/qlib.git`.

## Active route

- evidence route: `docs/absolute_return_direct_v1/evidence/COURAGE_TECHNICAL_ROUTE_STRICT_20260818.md`;
- evidence SHA-256: `ef6534868cd42e554f6dc7903e35459b42ecd21c020cf83e7340ab81938d9a91`;
- implementation decisions: `examples/absolute_return_direct_v1/configs/absolute_return_c1_implementation_decisions_v1.json`;
- implementation-decision SHA-256: `baf373d37918b9ef91efd026e25e9f55bb720b8749ce698c4de0c11de651fe45`.
- V2 target/market contract: `docs/absolute_return_market_residual_v1/TARGET_AND_MARKET_CONTRACT.md`;
- market/residual identity: exactly `absolute_return_market_residual_v1`.
- bounded causal market gate: `docs/absolute_return_market_state_v1/MARKET_STATE_GATE_REPORT.md`;
- market gate terminal state: `FAIL_MARKET_COMMON_RETURN_GATE / EARLY_STOP_AFTER_ORIGIN_2026_01 / RESIDUAL_TRAINING_NOT_AUTHORIZED`.

The direct-return baseline identity is exactly `absolute_return_direct_v1`. Historical `courage_strict_*` strings
inside frozen manifests, checkpoint schemas and evidence are provenance aliases only; they are not active experiment
names and must not be used for a new run.

## Storage

- external source data: `/data1/lxl/workspace/datasets/.tmp/dataset`;
- Xianyu source: `/data1/lxl/workspace/datasets/.tmp/dataset/xianyu`;
- governed generated data: `/data1/lxl/workspace/datasets/.tmp/qlib/data/absolute_return_direct_v1`;
- experiment artifacts: `/data1/lxl/workspace/datasets/.tmp/qlib/artifacts/absolute_return_direct_v1`;
- V2 governed overlay data: `/data1/lxl/workspace/datasets/.tmp/qlib/data/absolute_return_market_residual_v1`;
- V2 experiment artifacts: `/data1/lxl/workspace/datasets/.tmp/qlib/artifacts/absolute_return_market_residual_v1`;
- project virtual environment: `/data1/lxl/workspace/datasets/.tmp/qlib/.venv`.

No active code, configuration, catalog, command or generated artifact may resolve an ACOT path. The external raw
vendor dataset remains read-only at `/data1/lxl/workspace/datasets/.tmp/dataset/xianyu`; source facts imported during
the one-time transfer must be copied under this repository's `data/absolute_return_direct_v1/source/` identity.

Do not commit raw data, generated Qlib bins, checkpoints, predictions, or credentials. Never create or use paths
named `AQuantLab` or `AQuantLab_raw`.

## Project boundary

`absolute_return_direct_v1` is frozen and must not be modified or overwritten by the market/residual experiment.
New code, contracts, generated data, artifacts, recorder identities and reports must use an `absolute_return_*`
namespace. The market/residual experiment may read accepted direct-return provider/Label facts as immutable inputs,
but may not reuse its learned scalers, checkpoints, optimizer
state, predictions or selection decisions. Do not import V3, Long Alpha LA0--LA10, old authorizations, strategy,
backtest, or trading code.

All V2 learned state must be fitted from scratch. Train ends before 2026-03-02; March is checkpoint-selection Valid,
April is Development replay only; May remains reserved and June remains sealed. No V2 path may read or probe data
at or after 2026-05-01. ACC is reported as a diagnostic, not a selection gate.

The subsequent `absolute_return_market_state_v1` study used rolling Train/Valid origins and stopped after the first
January gate failed. It read nothing on or after 2026-04-01. Its terminal manifest forbids February/March follow-up
origin training under that contract and forbids state-normalized stock-residual training. A future absolute-return
model may proceed only under a new contract with genuinely new, PIT-audited index, ETF or index-futures information;
it may not repeat the same six market aggregates under a renamed experiment.

## Mandatory training-curve artifact

Every new formal model-training run, regardless of experiment namespace, is incomplete until it has produced and
verified both step-level Train/Valid loss records and a Train-versus-Valid loss figure. The canonical documentation
artifact is exactly `TRAIN_VALID_LOSS_CURVE.png`, modeled after
`docs/absolute_return_step_curve_v1/TRAIN_VALID_LOSS_CURVE.png`.

- Record the current Train-window loss and full fixed-Valid loss at every configured validation step; do not use a
  cumulative Train average or a changing/subsampled Valid population.
- Plot the unsmoothed recorded values against global optimizer step and mark the selected best checkpoint.
- Preserve `loss_curve.json` next to the checkpoints and `TRAIN_VALID_LOSS_CURVE.png` in both the run artifact and
  its training-report documentation directory.
- Link the figure from the run's training report and state the validation interval and best step.
- A missing, stale, hash-mismatched, or non-reproducible curve is `TRAINING_ARTIFACTS_INCOMPLETE`; do not report the
  training delivery as complete until corrected.

The repository-wide policy is `docs/TRAINING_ARTIFACT_POLICY.md`.
