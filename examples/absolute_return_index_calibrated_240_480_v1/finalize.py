"""Freeze the first-origin terminal failure with byte-level provenance."""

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


def main() -> None:
    root = Path.cwd().resolve()
    artifact = root / "artifacts" / EXPERIMENT
    origin = artifact / "origin_2026_01"
    evaluation = json.loads((origin / "evaluation.json").read_text())
    manifest = json.loads((origin / "manifest.json").read_text())
    if evaluation["origin_gate"] != "FAIL" or manifest["decision"] != "FAIL":
        raise RuntimeError("finalizer requires the first-origin failure")
    for later in ("origin_2026_02", "origin_2026_03"):
        if (artifact / later).exists():
            raise RuntimeError(f"post-failure origin exists: {later}")
    documented = {}
    for name in ("TRAIN_VALID_LOSS_CURVE.png", "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png"):
        source = origin / name
        copy = root / "docs" / EXPERIMENT / name
        if sha256(source) != sha256(copy):
            raise RuntimeError(f"documentation copy mismatch: {name}")
        documented[name] = sha256(source)
    terminal = {
        "schema_version": "absolute_return_index_calibrated_240_480_terminal_v1",
        "experiment_id": EXPERIMENT,
        "decision": "FAIL_INDEX_CALIBRATED_240_480_GATE",
        "early_stop_after": "origin_2026_01",
        "later_origins_executed": False,
        "stock_residual_training_authorized": False,
        "contract_sha256": sha256(root / "examples" / EXPERIMENT / "contract_v1.json"),
        "data_module_sha256": sha256(root / "qlib/contrib/data/absolute_return_index_calibrated_240_480_v1.py"),
        "model_module_sha256": sha256(root / "qlib/contrib/model/patchtst_absolute_return_index_calibrated_240_480_v1.py"),
        "trainer_module_sha256": sha256(root / "qlib/contrib/model/absolute_return_index_calibrated_240_480_v1.py"),
        "alignment_evaluation_sha256": sha256(root / "artifacts/absolute_return_index_target_alignment_v1/evaluation.json"),
        "origin_manifest_sha256": sha256(origin / "manifest.json"),
        "evaluation_sha256": sha256(origin / "evaluation.json"),
        "report": f"docs/{EXPERIMENT}/MARKET_STATE_GATE_REPORT.md",
        "report_sha256": sha256(root / "docs" / EXPERIMENT / "MARKET_STATE_GATE_REPORT.md"),
        "documented_training_artifact_sha256": documented,
        "april_read": False,
        "may_read": False,
        "june_read": False,
        "refit": False,
        "strategy": False,
        "backtest": False,
        "trading": False,
        "remote_push": False,
    }
    (artifact / "_terminal_manifest.json").write_text(
        json.dumps(terminal, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"decision": terminal["decision"], "manifest": str(artifact / "_terminal_manifest.json")}))


if __name__ == "__main__":
    main()
