"""Fail-closed verifier for the terminal market-state experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from qlib.contrib.data.absolute_return_market_state_v1 import ORIGINS_V1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str) -> None:
    if not path.is_file() or sha256(path) != expected:
        raise RuntimeError(f"hash mismatch: {path}")


def main() -> None:
    root = Path.cwd().resolve()
    artifact = root / "artifacts/absolute_return_market_state_v1"
    terminal_path = artifact / "_terminal_manifest.json"
    terminal = json.loads(terminal_path.read_text())
    if terminal["decision"] != "FAIL_MARKET_COMMON_RETURN_GATE":
        raise RuntimeError("terminal decision drift")
    if terminal["early_stop_after"] != "origin_2026_01":
        raise RuntimeError("early-stop identity drift")
    if terminal["residual_training_authorized_by_gate"]:
        raise RuntimeError("residual training was incorrectly authorized")
    if terminal["april_read"] or terminal["may_read"] or terminal["june_read"]:
        raise RuntimeError("reserved period entered the terminal study")
    for origin in tuple(ORIGINS_V1)[1:]:
        if (artifact / origin).exists():
            raise RuntimeError(f"post-failure origin unexpectedly exists: {origin}")
    if (root / "artifacts/absolute_return_state_normalized_residual_v1").exists():
        raise RuntimeError("forbidden residual training artifact exists")
    require_hash(
        root / "examples/absolute_return_market_state_v1/contract_v1.json",
        terminal["contract_sha256"],
    )
    require_hash(
        root / "qlib/contrib/data/absolute_return_market_state_v1.py",
        terminal["data_module_sha256"],
    )
    require_hash(
        root / "qlib/contrib/model/patchtst_absolute_return_market_state_v1.py",
        terminal["model_module_sha256"],
    )
    require_hash(
        root / "qlib/contrib/model/absolute_return_market_state_v1.py",
        terminal["trainer_module_sha256"],
    )
    require_hash(
        root / terminal["report"],
        terminal["report_sha256"],
    )
    require_hash(
        root / "docs/absolute_return_market_state_v1/DATA_SOURCE_AVAILABILITY.md",
        terminal["data_source_availability_sha256"],
    )
    origin = artifact / "origin_2026_01"
    require_hash(origin / "manifest.json", terminal["origin_manifest_sha256"]["origin_2026_01"])
    origin_manifest = json.loads((origin / "manifest.json").read_text())
    for name, field in (("best.pt", "best_checkpoint_sha256"), ("last.pt", "last_checkpoint_sha256")):
        require_hash(origin / name, origin_manifest[field])
        if (origin / f"{name}.sha256").read_text().strip() != origin_manifest[field]:
            raise RuntimeError(f"checkpoint sidecar mismatch: {name}")
    for name, digest in terminal["documented_training_artifact_sha256"].items():
        require_hash(origin / name, digest)
        require_hash(root / "docs/absolute_return_market_state_v1" / name, digest)
    required = {
        "loss_curve.json",
        "valid_predictions.parquet",
        "daily_metrics.csv",
        "BEST_CHECKPOINT_GROUPED_METRICS.csv",
        "ridge_coefficients.json",
        "train_scalers.json",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    }
    missing = sorted(name for name in required if not (origin / name).is_file())
    if missing:
        raise RuntimeError(f"missing mandatory artifacts: {missing}")
    print(
        json.dumps(
            {
                "decision": terminal["decision"],
                "early_stop_verified": True,
                "hashes_verified": True,
                "training_artifacts_verified": True,
                "reserved_periods_absent": True,
                "residual_training_absent": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
