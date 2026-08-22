"""Fail-closed verifier for the corrected 240/480-minute terminal result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


EXPERIMENT = "absolute_return_index_calibrated_240_480_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path) -> dict[str, bool | str]:
    artifact = root / "artifacts" / EXPERIMENT
    terminal = json.loads((artifact / "_terminal_manifest.json").read_text())
    if terminal["decision"] != "FAIL_INDEX_CALIBRATED_240_480_GATE":
        raise RuntimeError("terminal decision drift")
    if terminal["early_stop_after"] != "origin_2026_01":
        raise RuntimeError("early-stop drift")
    if terminal["stock_residual_training_authorized"]:
        raise RuntimeError("residual training incorrectly authorized")
    if any(terminal[key] for key in ("april_read", "may_read", "june_read")):
        raise RuntimeError("reserved data entered experiment")
    for later in ("origin_2026_02", "origin_2026_03"):
        if (artifact / later).exists():
            raise RuntimeError(f"post-failure origin exists: {later}")
    checks = {
        "contract_sha256": root / "examples" / EXPERIMENT / "contract_v1.json",
        "data_module_sha256": root / "qlib/contrib/data/absolute_return_index_calibrated_240_480_v1.py",
        "model_module_sha256": root / "qlib/contrib/model/patchtst_absolute_return_index_calibrated_240_480_v1.py",
        "trainer_module_sha256": root / "qlib/contrib/model/absolute_return_index_calibrated_240_480_v1.py",
        "alignment_evaluation_sha256": root / "artifacts/absolute_return_index_target_alignment_v1/evaluation.json",
        "origin_manifest_sha256": artifact / "origin_2026_01/manifest.json",
        "evaluation_sha256": artifact / "origin_2026_01/evaluation.json",
        "report_sha256": root / terminal["report"],
    }
    for field, path in checks.items():
        if not path.is_file() or sha256(path) != terminal[field]:
            raise RuntimeError(f"hash mismatch: {path}")
    origin = artifact / "origin_2026_01"
    manifest = json.loads((origin / "manifest.json").read_text())
    for name, field in (("best.pt", "best_checkpoint_sha256"), ("last.pt", "last_checkpoint_sha256")):
        if sha256(origin / name) != manifest[field]:
            raise RuntimeError(f"checkpoint hash mismatch: {name}")
        if (origin / f"{name}.sha256").read_text().strip() != manifest[field]:
            raise RuntimeError(f"checkpoint sidecar mismatch: {name}")
    required = {
        "loss_curve.json",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        "train_scalers.json",
        "calibration.json",
        "evaluation_predictions.parquet",
        "daily_metrics.csv",
        "ridge_coefficients.json",
    }
    missing = sorted(name for name in required if not (origin / name).is_file())
    if missing:
        raise RuntimeError(f"missing artifacts: {missing}")
    for name, digest in terminal["documented_training_artifact_sha256"].items():
        if sha256(origin / name) != digest or sha256(root / "docs" / EXPERIMENT / name) != digest:
            raise RuntimeError(f"documented artifact mismatch: {name}")
    return {
        "decision": terminal["decision"],
        "hashes_verified": True,
        "training_artifacts_verified": True,
        "early_stop_verified": True,
        "reserved_periods_absent": True,
    }


def main() -> None:
    print(json.dumps(verify(Path.cwd().resolve()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
