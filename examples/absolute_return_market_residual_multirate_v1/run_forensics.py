"""Bounded March/April stability forensics for the multi-rate checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from examples.absolute_return_step_curve_v1.run_comparative_forensics import (
    _align,
    _diagnose,
    _json,
    _sector_metrics,
)
from examples.absolute_return_market_residual_v1.run_score_exposure_forensics import (
    PERIODS,
    _analysis_feature_names,
    extract_signal_features,
)
from qlib.contrib.data.absolute_return_market_residual_v1.forensics import (
    aggregate_correlation_matrix,
    cross_sectional_rank_ic_by_time,
    timestamp_rank_correlations,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/absolute_return_market_residual_multirate_v1/forensics"
HORIZONS = (120, 240, 480)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError(f"immutable forensic output exists: {OUTPUT}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    protected: dict[str, str] = {}
    exposure_rows, payoff_rows, metric_rows, similarity_rows = [], [], [], []
    population_rows = []
    staging = Path(tempfile.mkdtemp(prefix=".multirate-forensics-", dir=OUTPUT.parent))
    try:
        for period in ("march", "april"):
            paths = {
                "multirate": ROOT
                / f"artifacts/absolute_return_market_residual_multirate_v1/evaluation/{period}/stock_predictions.parquet",
                "v1_step2000": ROOT
                / f"artifacts/absolute_return_step_curve_v1/run_v1/comparative_forensic_inputs/v1_step2000_{period}.parquet",
                "v2_epoch1": ROOT
                / f"artifacts/absolute_return_market_residual_v1/{period}/stock_predictions.parquet",
            }
            for path in paths.values():
                protected[str(path.relative_to(ROOT))] = _sha256(path)
            base = pd.read_parquet(paths["v1_step2000"])
            frames = {
                "v1_step2000": base,
                "multirate": _align(pd.read_parquet(paths["multirate"]), base),
                "v2_epoch1": _align(pd.read_parquet(paths["v2_epoch1"]), base),
            }
            features, names, industry, _known, _summary = extract_signal_features(
                provider_root=ROOT / PERIODS[period]["provider"],
                overlay_root=ROOT / PERIODS[period]["overlay"],
                predictions=base,
            )
            selected_names = _analysis_feature_names(names)
            selected = features[:, [names.index(name) for name in selected_names]]
            for horizon in HORIZONS:
                masks = {
                    name: frame[f"valid_{horizon}"].to_numpy(dtype=bool)
                    for name, frame in frames.items()
                }
                valid = np.logical_and.reduce(list(masks.values()))
                population_rows.append(
                    {
                        "period": period,
                        "horizon": horizon,
                        "strict_intersection_rows": int(valid.sum()),
                        **{
                            f"{name}_valid_rows": int(mask.sum())
                            for name, mask in masks.items()
                        },
                    }
                )
                target = base.loc[valid, f"alpha_target_{horizon}"].to_numpy(
                    dtype=np.float64
                )
                time = base.loc[valid, "calendar_index"].to_numpy(dtype=np.int64)
                x = selected[valid]
                _, _, payoff_matrix = timestamp_rank_correlations(
                    time, x, np.zeros(len(time), dtype=np.float64), target
                )
                payoff = aggregate_correlation_matrix(payoff_matrix, selected_names)
                payoff = payoff.rename(columns={"mean": "future_payoff"})
                payoff.insert(0, "horizon", horizon)
                payoff.insert(0, "period", period)
                payoff_rows.append(payoff)
                scores = {}
                for name, frame in frames.items():
                    scores[name] = frame.loc[
                        valid, f"alpha_prediction_{horizon}"
                    ].to_numpy(dtype=np.float64)
                score = scores["multirate"]
                _, matrix, _ = timestamp_rank_correlations(time, x, score, target)
                exposure = aggregate_correlation_matrix(matrix, selected_names)
                exposure = exposure.rename(columns={"mean": "score_exposure"})
                exposure.insert(0, "horizon", horizon)
                exposure.insert(0, "period", period)
                exposure.insert(0, "model", "multirate")
                exposure_rows.append(exposure)
                metric_rows.append(
                    {
                        "model": "multirate",
                        "period": period,
                        "horizon": horizon,
                        **_sector_metrics(
                            score=score,
                            target=target,
                            time=time,
                            industry=industry[valid],
                        ),
                    }
                )
                for other in ("v1_step2000", "v2_epoch1"):
                    correlation = cross_sectional_rank_ic_by_time(
                        score, scores[other], time
                    )
                    similarity_rows.append(
                        {
                            "period": period,
                            "horizon": horizon,
                            "other": other,
                            "mean_timestamp_score_rank_correlation": float(
                                correlation.mean()
                            ),
                        }
                    )
        exposure = pd.concat(exposure_rows, ignore_index=True)
        payoff = pd.concat(payoff_rows, ignore_index=True)
        metrics = pd.DataFrame(metric_rows)
        diagnosis = _diagnose(exposure, payoff, metrics, "multirate")
        exposure.to_csv(staging / "score_exposures.csv", index=False)
        payoff.to_csv(staging / "factor_payoffs.csv", index=False)
        metrics.to_csv(staging / "model_period_metrics.csv", index=False)
        pd.DataFrame(similarity_rows).to_csv(
            staging / "score_similarity.csv", index=False
        )
        pd.DataFrame(population_rows).to_csv(staging / "population.csv", index=False)
        after = {path: _sha256(ROOT / path) for path in protected}
        if after != protected:
            raise RuntimeError("forensic input changed during read")
        _json(
            staging / "summary.json",
            {
                "schema_version": "courage_strict_v2_multirate_forensics_v1",
                "decision": "PASS_BOUNDED_MULTIRATE_STABILITY_FORENSICS",
                "diagnosis": diagnosis,
                "protected_input_sha256": protected,
                "protected_hashes_before_after_equal": True,
                "training_executed": False,
                "checkpoint_selection_executed": False,
                "may_read": False,
                "june_read": False,
            },
        )
        os.replace(staging, OUTPUT)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps(diagnosis, ensure_ascii=False))


if __name__ == "__main__":
    main()
