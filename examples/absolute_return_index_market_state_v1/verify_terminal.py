"""Fail-closed verifier for the external-index market-state terminal result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


EXPERIMENT = "absolute_return_index_market_state_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str) -> None:
    if not path.is_file() or sha256(path) != expected:
        raise RuntimeError(f"hash mismatch: {path}")


def verify(root: Path) -> dict[str, bool | str]:
    artifact = root / "artifacts" / EXPERIMENT
    terminal = json.loads((artifact / "_terminal_manifest.json").read_text())
    if terminal["decision"] != "FAIL_INDEX_MARKET_COMMON_RETURN_GATE":
        raise RuntimeError("terminal decision drift")
    if terminal["early_stop_after"] != "origin_2026_01":
        raise RuntimeError("early-stop identity drift")
    if terminal["residual_training_authorized_by_gate"]:
        raise RuntimeError("residual training incorrectly authorized")
    if any(terminal[key] for key in ("april_read", "may_read", "june_read")):
        raise RuntimeError("reserved period entered terminal study")
    for later in ("origin_2026_02", "origin_2026_03"):
        if (artifact / later).exists():
            raise RuntimeError(f"post-failure origin exists: {later}")
    checks = {
        "contract_sha256": root / "examples" / EXPERIMENT / "contract_v1.json",
        "data_module_sha256": root / "qlib/contrib/data/absolute_return_index_market_state_v1.py",
        "model_module_sha256": root / "qlib/contrib/model/patchtst_absolute_return_index_market_state_v1.py",
        "trainer_module_sha256": root / "qlib/contrib/model/absolute_return_index_market_state_v1.py",
        "source_manifest_sha256": root / "data" / EXPERIMENT / "index_overlay" / "manifest.json",
        "report_sha256": root / terminal["report"],
        "source_report_sha256": root / terminal["source_report"],
    }
    for field, path in checks.items():
        require_hash(path, terminal[field])
    origin = artifact / "origin_2026_01"
    require_hash(origin / "manifest.json", terminal["origin_manifest_sha256"])
    origin_manifest = json.loads((origin / "manifest.json").read_text())
    for name, field in (("best.pt", "best_checkpoint_sha256"), ("last.pt", "last_checkpoint_sha256")):
        require_hash(origin / name, origin_manifest[field])
        if (origin / f"{name}.sha256").read_text().strip() != origin_manifest[field]:
            raise RuntimeError(f"checkpoint sidecar mismatch: {name}")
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
    for name, digest in terminal["documented_training_artifact_sha256"].items():
        require_hash(origin / name, digest)
        require_hash(root / "docs" / EXPERIMENT / name, digest)
    contract = json.loads((root / "examples" / EXPERIMENT / "contract_v1.json").read_text())
    for code, digest in contract["source"]["sha256"].items():
        require_hash(Path(contract["source"]["root"]) / "index_1min" / f"{code}.parquet", digest)
    return {
        "decision": terminal["decision"],
        "early_stop_verified": True,
        "hashes_verified": True,
        "training_artifacts_verified": True,
        "reserved_periods_absent": True,
        "later_origins_absent": True,
    }


def main() -> None:
    print(json.dumps(verify(Path.cwd().resolve()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
