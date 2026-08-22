"""Compare V1 step-2000, V1 epoch-1, and V2 epoch-1 score exposures."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.absolute_return_market_residual_v1.run_score_exposure_forensics import (
    PERIODS,
    _analysis_feature_names,
    _timestamp_spread,
    extract_signal_features,
)
from qlib.contrib.data.absolute_return_market_residual_v1.forensics import (
    aggregate_correlation_matrix,
    assert_before_reserved_boundary,
    cross_sectional_rank_ic_by_time,
    sector_neutralize,
    timestamp_rank_correlations,
)

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / (
    "artifacts/absolute_return_step_curve_v1/run_v1/comparative_forensic_inputs"
)
OUTPUT = ROOT / "docs/absolute_return_step_curve_v1/comparative_forensics"
HORIZONS = (120, 240, 480)
MODELS = ("v1_step2000", "v1_epoch1", "v2_epoch1")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value: Any) -> None:
    def safe(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): safe(observed) for key, observed in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(observed) for observed in item]
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating, float)):
            return float(item) if math.isfinite(float(item)) else None
        return item

    path.write_text(
        json.dumps(
            safe(value),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _align(source: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    keys = ["calendar_index", "instrument"]
    if source.duplicated(keys).any() or base.duplicated(keys).any():
        raise RuntimeError("comparative forensic key duplication")
    indexed = source.set_index(keys)
    wanted = pd.MultiIndex.from_frame(base[keys])
    if (
        len(indexed) != len(wanted)
        or not indexed.index.isin(wanted).all()
        or not wanted.isin(indexed.index).all()
    ):
        raise RuntimeError("comparative forensic key mismatch")
    aligned = indexed.reindex(wanted).reset_index()
    if len(aligned) != len(base):
        raise RuntimeError("comparative forensic key mismatch")
    return aligned


def _sector_metrics(
    *, score: np.ndarray, target: np.ndarray, time: np.ndarray, industry: np.ndarray
) -> dict[str, float]:
    raw = cross_sectional_rank_ic_by_time(score, target, time)
    neutral_score = sector_neutralize(score, time, industry)
    neutral_target = sector_neutralize(target, time, industry)
    valid = np.isfinite(neutral_score) & np.isfinite(neutral_target)
    neutral = cross_sectional_rank_ic_by_time(
        neutral_score[valid], neutral_target[valid], time[valid]
    )
    return {
        "raw_rank_ic": float(raw.mean()),
        "sector_neutral_rank_ic": float(neutral.mean()),
        "raw_spread": _timestamp_spread(score, target, time),
        "sector_neutral_spread": _timestamp_spread(
            neutral_score[valid], neutral_target[valid], time[valid]
        ),
        "known_industry_rows": int(valid.sum()),
    }


def _diagnose(
    exposure: pd.DataFrame, payoff: pd.DataFrame, metrics: pd.DataFrame, model: str
) -> dict[str, Any]:
    score = (
        exposure.loc[exposure.model == model]
        .pivot_table(
            index=["horizon", "feature"], columns="period", values="score_exposure"
        )
        .reset_index()
        .rename(columns={"march": "score_march", "april": "score_april"})
    )
    future = (
        payoff.pivot_table(
            index=["horizon", "feature"], columns="period", values="future_payoff"
        )
        .reset_index()
        .rename(columns={"march": "payoff_march", "april": "payoff_april"})
    )
    combined = score.merge(future, on=["horizon", "feature"], validate="one_to_one")
    combined["score_delta"] = combined.score_april - combined.score_march
    combined["score_same_sign"] = combined.score_march * combined.score_april >= 0
    combined["score_stable"] = combined.score_same_sign & (
        combined.score_delta.abs() < 0.15
    )
    combined["payoff_sign_flip"] = combined.payoff_march * combined.payoff_april < 0
    material = combined.loc[
        combined[["score_march", "score_april"]].abs().max(axis=1) >= 0.10
    ]
    stable_flip = int((material.score_stable & material.payoff_sign_flip).sum())
    shifted = int((~material.score_stable).sum())
    april = metrics.loc[
        (metrics.model == model)
        & (metrics.period == "april")
        & metrics.horizon.isin((240, 480))
    ]
    sector_recovers = bool((april.sector_neutral_rank_ic > 0).all())
    if stable_flip and shifted:
        diagnosis = "MULTIFACTOR_INSTABILITY"
    elif stable_flip:
        diagnosis = "FACTOR_PAYOFF_REVERSAL_DOMINANT"
    elif shifted:
        diagnosis = "REPRESENTATION_EXPOSURE_SHIFT_DOMINANT"
    else:
        diagnosis = "NO_MATERIAL_EXPOSURE_DIAGNOSIS"
    return {
        "model": model,
        "diagnosis": diagnosis,
        "material_feature_horizon_rows": len(material),
        "stable_exposure_payoff_flip_rows": stable_flip,
        "shifted_exposure_rows": shifted,
        "sector_neutral_recovers_240_480": sector_recovers,
        "top_exposures": (
            material.assign(
                max_abs=material[["score_march", "score_april"]].abs().max(axis=1)
            )
            .nlargest(15, "max_abs")
            .drop(columns="max_abs")
            .to_dict(orient="records")
        ),
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if OUTPUT.exists():
        raise RuntimeError(f"immutable comparative output exists: {OUTPUT}")
    manifest = json.loads((INPUT / "_input_manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("decision") != "PASS_BOUNDED_V1_COMPARATIVE_FORENSIC_INPUTS"
        or manifest.get("may_read") is not False
        or manifest.get("june_read") is not False
    ):
        raise RuntimeError("comparative input manifest boundary drift")
    protected = {record["path"]: record["sha256"] for record in manifest["records"]}
    protected.update(
        {
            "artifacts/absolute_return_market_residual_v1/march/stock_predictions.parquet": _sha256(
                ROOT
                / "artifacts/absolute_return_market_residual_v1/march/stock_predictions.parquet"
            ),
            "artifacts/absolute_return_market_residual_v1/april/stock_predictions.parquet": _sha256(
                ROOT
                / "artifacts/absolute_return_market_residual_v1/april/stock_predictions.parquet"
            ),
        }
    )
    staging = Path(tempfile.mkdtemp(prefix=".v1-v2-compare-", dir=OUTPUT.parent))
    exposure_rows: list[pd.DataFrame] = []
    payoff_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    similarity_rows: list[dict[str, Any]] = []
    population_rows: list[dict[str, Any]] = []
    extraction_summary: dict[str, Any] = {}
    try:
        for period in ("march", "april"):
            base = pd.read_parquet(INPUT / f"v1_step2000_{period}.parquet")
            assert_before_reserved_boundary(base.datetime)
            epoch1 = _align(
                pd.read_parquet(INPUT / f"v1_epoch1_{period}.parquet"), base
            )
            v2 = _align(
                pd.read_parquet(
                    ROOT
                    / f"artifacts/absolute_return_market_residual_v1/{period}/stock_predictions.parquet"
                ),
                base,
            )
            model_frames = {
                "v1_step2000": base,
                "v1_epoch1": epoch1,
                "v2_epoch1": v2,
            }
            features, names, industry, _known, extraction = extract_signal_features(
                provider_root=ROOT / PERIODS[period]["provider"],
                overlay_root=ROOT / PERIODS[period]["overlay"],
                predictions=base,
            )
            selected_names = _analysis_feature_names(names)
            selected = features[:, [names.index(name) for name in selected_names]]
            extraction_summary[period] = extraction
            for horizon in HORIZONS:
                model_masks = {
                    model: frame[f"valid_{horizon}"].to_numpy(dtype=bool)
                    for model, frame in model_frames.items()
                }
                valid = np.logical_and.reduce(list(model_masks.values()))
                population_rows.append(
                    {
                        "period": period,
                        "horizon": horizon,
                        **{
                            f"{model}_valid_rows": int(mask.sum())
                            for model, mask in model_masks.items()
                        },
                        "strict_intersection_rows": int(valid.sum()),
                        **{
                            f"{model}_excluded_by_intersection": int(
                                (mask & ~valid).sum()
                            )
                            for model, mask in model_masks.items()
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
                payoff_agg = aggregate_correlation_matrix(payoff_matrix, selected_names)
                payoff_agg = payoff_agg.rename(columns={"mean": "future_payoff"})
                payoff_agg.insert(0, "horizon", horizon)
                payoff_agg.insert(0, "period", period)
                payoff_rows.append(payoff_agg)
                scores = {}
                for model, frame in model_frames.items():
                    score = frame.loc[valid, f"alpha_prediction_{horizon}"].to_numpy(
                        dtype=np.float64
                    )
                    scores[model] = score
                    _, score_matrix, _ = timestamp_rank_correlations(
                        time, x, score, target
                    )
                    score_agg = aggregate_correlation_matrix(
                        score_matrix, selected_names
                    ).rename(columns={"mean": "score_exposure"})
                    score_agg.insert(0, "horizon", horizon)
                    score_agg.insert(0, "period", period)
                    score_agg.insert(0, "model", model)
                    exposure_rows.append(score_agg)
                    metric_rows.append(
                        {
                            "model": model,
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
                for left, right in (
                    ("v1_step2000", "v1_epoch1"),
                    ("v1_step2000", "v2_epoch1"),
                    ("v1_epoch1", "v2_epoch1"),
                ):
                    correlation = cross_sectional_rank_ic_by_time(
                        scores[left], scores[right], time
                    )
                    similarity_rows.append(
                        {
                            "period": period,
                            "horizon": horizon,
                            "left": left,
                            "right": right,
                            "mean_timestamp_score_rank_correlation": float(
                                correlation.mean()
                            ),
                        }
                    )
            del features, selected
        exposure = pd.concat(exposure_rows, ignore_index=True)
        payoff = pd.concat(payoff_rows, ignore_index=True)
        metrics = pd.DataFrame(metric_rows)
        similarity = pd.DataFrame(similarity_rows)
        populations = pd.DataFrame(population_rows)
        diagnoses = [_diagnose(exposure, payoff, metrics, model) for model in MODELS]
        input_after = {path: _sha256(ROOT / path) for path in protected}
        if input_after != protected:
            raise RuntimeError("comparative forensic input changed")
        exposure.to_csv(staging / "score_exposures.csv", index=False)
        payoff.to_csv(staging / "factor_payoffs.csv", index=False)
        metrics.to_csv(staging / "model_period_metrics.csv", index=False)
        similarity.to_csv(staging / "score_similarity.csv", index=False)
        populations.to_csv(staging / "population_intersection.csv", index=False)
        summary = {
            "schema_version": "courage_strict_v1_v2_comparative_forensics_v1",
            "decision": "PASS_BOUNDED_COMPARATIVE_SCORE_EXPOSURE_FORENSICS",
            "models": list(MODELS),
            "periods": ["march", "april"],
            "horizons": list(HORIZONS),
            "diagnoses": diagnoses,
            "population_policy": "STRICT_INTERSECTION_OF_ALL_THREE_MODEL_VALID_MASKS_PER_PERIOD_HORIZON",
            "population_audit": populations.to_dict(orient="records"),
            "extraction": extraction_summary,
            "protected_input_sha256": protected,
            "protected_hashes_before_after_equal": True,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "may_read": False,
            "june_read": False,
        }
        _json(staging / "summary.json", summary)
        os.replace(staging, OUTPUT)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(
        json.dumps({"output": str(OUTPUT), "diagnoses": diagnoses}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
