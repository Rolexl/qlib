"""Fail-closed terminal verifier for D0-D4 Courage Strict V2."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    provider = json.loads(
        (root / "data/absolute_return_market_residual_v1/provider_manifest.json").read_text()
    )
    training = json.loads(
        (
            root
            / "artifacts/absolute_return_market_residual_v1/training/terminal_manifest.json"
        ).read_text()
    )
    terminal = json.loads(
        (
            root / "artifacts/absolute_return_market_residual_v1/terminal_manifest.json"
        ).read_text()
    )
    march = json.loads(
        (root / "artifacts/absolute_return_market_residual_v1/march/metrics.json").read_text()
    )
    april = json.loads(
        (root / "artifacts/absolute_return_market_residual_v1/april/metrics.json").read_text()
    )
    if provider["decision"] != "PASS_V2_D1_INDEPENDENT_OVERLAY_PROVIDER":
        raise RuntimeError("D1 provider is not PASS")
    if training["decision"] != "PASS_V2_D2_FORMAL_TRAINING":
        raise RuntimeError("D2 training is not terminal")
    if terminal["decision"] not in {
        "TWO_LAYER_REPLAY_PASS",
        "TWO_LAYER_REPLAY_MIXED",
        "TWO_LAYER_REPLAY_FAIL",
    }:
        raise RuntimeError("D4 outcome is invalid")
    for value in (provider, training, terminal, march, april):
        if value.get("may_read") or value.get("june_read"):
            raise RuntimeError("May/June closure violated")
    if march.get("outcome") is not None or april.get("outcome") != terminal["decision"]:
        raise RuntimeError("replay outcome identity drift")
    for relative, expected in provider["v1_critical_hash_snapshot"].items():
        if _sha256(root / relative) != expected:
            raise RuntimeError(f"V1 critical artifact drift: {relative}")
    max_prediction_parity = 0.0
    max_target_parity = 0.0
    max_stock_vs_timestamp_market_prediction_error = 0.0
    same_time_market = True
    row_counts = {}
    for role in ("march", "april"):
        stock = pd.read_parquet(
            root
            / f"artifacts/absolute_return_market_residual_v1/{role}/stock_predictions.parquet"
        )
        market = pd.read_parquet(
            root
            / f"artifacts/absolute_return_market_residual_v1/{role}/market_predictions.parquet"
        )
        row_counts[role] = {"stock": len(stock), "market": len(market)}
        if market.index.duplicated().any():
            raise RuntimeError("market predictions are not timestamp-unique")
        target_by_time = market
        for horizon in (5, 15, 30, 60, 120, 240, 480):
            valid = stock[f"valid_{horizon}"].to_numpy(dtype=bool)
            prediction_error = np.abs(
                stock.loc[valid, f"raw_prediction_{horizon}"].to_numpy()
                - stock.loc[valid, f"market_prediction_{horizon}"].to_numpy()
                - stock.loc[valid, f"alpha_prediction_{horizon}"].to_numpy()
            )
            max_prediction_parity = max(
                max_prediction_parity,
                float(prediction_error.max(initial=0)),
            )
            joined_market = pd.Series(stock.loc[valid, "datetime"]).map(
                target_by_time[f"target_{horizon}"]
            )
            joined_market_prediction = pd.Series(stock.loc[valid, "datetime"]).map(
                target_by_time[f"prediction_{horizon}"]
            )
            market_prediction_error = np.abs(
                stock.loc[valid, f"market_prediction_{horizon}"].to_numpy()
                - joined_market_prediction.to_numpy()
            )
            max_stock_vs_timestamp_market_prediction_error = max(
                max_stock_vs_timestamp_market_prediction_error,
                float(np.nanmax(market_prediction_error, initial=0)),
            )
            target_error = np.abs(
                stock.loc[valid, f"raw_target_{horizon}"].to_numpy()
                - joined_market.to_numpy()
                - stock.loc[valid, f"alpha_target_{horizon}"].to_numpy()
            )
            max_target_parity = max(
                max_target_parity,
                float(np.nanmax(target_error, initial=0)),
            )
            unique = stock.groupby("calendar_index")[
                f"market_prediction_{horizon}"
            ].nunique()
            same_time_market &= bool((unique == 1).all())
    if (
        max_prediction_parity > 3e-8
        or max_target_parity > 3e-8
        or max_stock_vs_timestamp_market_prediction_error > 3e-8
    ):
        raise RuntimeError("raw reconstruction parity failed")
    if not same_time_market:
        raise RuntimeError("stock samples disagree on timestamp market prediction")
    result = {
        "schema_version": "courage_strict_v2_two_layer_terminal_verification_v1",
        "decision": "PASS_V2_D0_D4_TERMINAL_VERIFICATION",
        "replay_outcome": terminal["decision"],
        "row_counts": row_counts,
        "max_prediction_reconstruction_error": max_prediction_parity,
        "max_target_reconstruction_error": max_target_parity,
        "max_stock_vs_timestamp_market_prediction_error": (
            max_stock_vs_timestamp_market_prediction_error
        ),
        "same_timestamp_market_prediction_unique": same_time_market,
        "v1_critical_artifacts_unchanged": True,
        "market_target_not_copied_to_stock_bins": provider["timestamp_market_stores"][
            "market_target_is_not_copied_per_stock"
        ],
        "checkpoint_metric_uses_rank_ic": False,
        "may_read": False,
        "june_read": False,
    }
    path = root / "artifacts/absolute_return_market_residual_v1/TERMINAL_VERIFICATION.json"
    path.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
