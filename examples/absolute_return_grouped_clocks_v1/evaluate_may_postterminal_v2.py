"""Run the accepted May provider through an in-process V1 reader adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import run_may_postterminal as may_v1

from qlib.contrib.data.absolute_return_direct_v1 import dataset as dataset_module

ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    ROOT
    / "examples/absolute_return_grouped_clocks_v1/may_postterminal_evaluation_config_v4.json"
)
V1_AUTHORIZATION = (
    ROOT
    / "examples/absolute_return_grouped_clocks_v1/may_postterminal_authorization_20260821_v3.json"
)
OPERATOR_STATEMENT = "打开5月，因为我后面还有6-7-8月数据可用。"
TRUE_AUTHORITIES = {
    "execution_authorized",
    "accepted_may_provider_read_authorized",
    "may_frozen_inference_authorized",
    "may_metric_publication_authorized",
}
FALSE_AUTHORITIES = {
    "source_materialization_authorized",
    "provider_materialization_authorized",
    "training_authorized",
    "checkpoint_selection_authorized",
    "scaler_fit_authorized",
    "june_read_authorized",
    "july_read_authorized",
    "august_read_authorized",
    "refit_authorized",
    "strategy_authorized",
    "backtest_authorized",
    "trading_authorized",
    "remote_push_authorized",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate(authorization_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if (
        config.get("operator_statement") != OPERATOR_STATEMENT
        or config.get("scope") != ["2026-05-01", "2026-06-01"]
        or config.get("reader_adapter", {}).get("disk_catalog_is_immutable") is not True
        or config.get("reader_adapter", {}).get("no_v1_reader_file_modified")
        is not True
    ):
        raise may_v1.MayPostterminalError("V2 evaluation config drift")
    for key in (
        "v3_materialization_authorization",
        "source_manifest",
        "provider_catalog",
        "checkpoint",
    ):
        identity = config[key]
        path = ROOT / identity["path"]
        if not path.is_file() or _sha256(path) != identity["sha256"]:
            raise may_v1.MayPostterminalError(f"V2 input drift: {key}")
    catalog = json.loads((ROOT / config["provider_catalog"]["path"]).read_text())
    if (
        catalog.get("decision") != config["reader_adapter"]["accepted_decision"]
        or catalog.get("evaluation_scope") != ["2026-05-01", "2026-06-01"]
        or catalog.get("may_read") is not True
        or catalog.get("june_read") is not False
        or catalog.get("training_executed") is not False
        or catalog.get("checkpoint_selection_executed") is not False
    ):
        raise may_v1.MayPostterminalError("accepted May provider semantic drift")
    if authorization.get("operator_statement") != OPERATOR_STATEMENT:
        raise may_v1.MayPostterminalError("V2 operator statement drift")
    if (
        authorization.get("operator_statement_sha256")
        != hashlib.sha256(OPERATOR_STATEMENT.encode()).hexdigest()
    ):
        raise may_v1.MayPostterminalError("V2 operator statement SHA drift")
    if (
        authorization.get("one_time_authorization") is not True
        or authorization.get("consumed_when_final_manifest_written") is not True
        or authorization.get("config")
        != {"path": CONFIG.relative_to(ROOT).as_posix(), "sha256": _sha256(CONFIG)}
        or authorization.get("runner")
        != {
            "path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
            "sha256": _sha256(Path(__file__).resolve()),
        }
    ):
        raise may_v1.MayPostterminalError("V2 authorization identity drift")
    authorities = authorization.get("authorities")
    if not isinstance(authorities, dict) or set(authorities) != (
        TRUE_AUTHORITIES | FALSE_AUTHORITIES
    ):
        raise may_v1.MayPostterminalError("V2 authority-key drift")
    if any(authorities[key] is not True for key in TRUE_AUTHORITIES) or any(
        authorities[key] is not False for key in FALSE_AUTHORITIES
    ):
        raise may_v1.MayPostterminalError("V2 authorization scope drift")
    return config, authorization


class _AcceptedMayProvider(dataset_module._Provider):
    """Exact V1 reader with one additional pre-validated provider decision."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        catalog_path = self.root / "_courage_strict_v1_qlib_catalog.json"
        self.catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if (
            self.catalog.get("decision") != "PASS_BOUNDED_MAY_POSTTERMINAL_PROVIDER"
            or self.catalog.get("evaluation_scope") != ["2026-05-01", "2026-06-01"]
            or self.catalog.get("june_read") is not False
        ):
            raise dataset_module.CourageStrictV1DatasetError(
                "May provider is not accepted"
            )
        coverage = self.catalog.get("coverage", {})
        expected_rows = int(coverage.get("calendar_rows", 0))
        expected_instruments = int(coverage.get("instruments", 0))
        if expected_rows <= dataset_module.LOOKBACK_V1 or expected_instruments <= 0:
            raise dataset_module.CourageStrictV1DatasetError(
                "May provider coverage drift"
            )
        self.calendar = pd.DatetimeIndex(
            pd.to_datetime(
                (self.root / "calendars/1min.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        )
        if (
            len(self.calendar) != expected_rows
            or not self.calendar.is_monotonic_increasing
            or self.calendar.max() >= pd.Timestamp("2026-06-01")
        ):
            raise dataset_module.CourageStrictV1DatasetError(
                "May provider calendar drift"
            )
        lines = (
            (self.root / "instruments/all.txt").read_text(encoding="utf-8").splitlines()
        )
        self.qlib_symbols = tuple(line.split("\t", 1)[0] for line in lines if line)
        self.symbols = tuple(
            dataset_module._from_qlib(symbol) for symbol in self.qlib_symbols
        )
        if len(self.symbols) != expected_instruments:
            raise dataset_module.CourageStrictV1DatasetError(
                "May provider instrument coverage drift"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    authorization_path = args.authorization.resolve()
    _validate(authorization_path)
    dataset_module._Provider = _AcceptedMayProvider
    may_v1.evaluate(V1_AUTHORIZATION)
    if int(os.environ["RANK"]) == 0:
        v1_auth_sha = _sha256(V1_AUTHORIZATION)
        output = may_v1.OUTPUT_BASE / f"authorization-{v1_auth_sha[:24]}"
        v1_manifest = output / "_may_postterminal_manifest.json"
        manifest = {
            "schema_version": "courage_strict_grouped_clocks_may_postterminal_evaluation_manifest_v4",
            "decision": "PASS_MAY_READER_ADAPTER_AND_FROZEN_EVALUATION",
            "authorization_consumed": True,
            "authorization_sha256": _sha256(authorization_path),
            "v3_materialization_authorization_sha256": v1_auth_sha,
            "v1_terminal_manifest_sha256": _sha256(v1_manifest),
            "provider_catalog_sha256": _sha256(
                ROOT / json.loads(CONFIG.read_text())["provider_catalog"]["path"]
            ),
            "disk_catalog_modified": False,
            "v1_reader_file_modified": False,
            "may_read": True,
            "june_read": False,
            "july_read": False,
            "august_read": False,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "scaler_fit_executed": False,
            "refit_executed": False,
            "strategy_executed": False,
            "backtest_executed": False,
            "trading_executed": False,
            "remote_push_executed": False,
        }
        _atomic_json(output / "_may_postterminal_evaluation_v4_manifest.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
