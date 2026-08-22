"""Finish an interrupted residual evaluation from immutable prediction shards."""

import json
from pathlib import Path
import numpy as np

from qlib.contrib.data.absolute_return_residual_feature_rebuild_v1 import EXPERIMENT_ID, ResidualFeatureDataset
from qlib.contrib.model.absolute_return_market_state_v1 import _atomic_json, _sha256
from qlib.contrib.model.absolute_return_residual_feature_rebuild_v1 import VALIDATION_STEPS, _finalize_evaluation


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    output = root / "artifacts" / EXPERIMENT_ID / "run_v1"
    dataset = ResidualFeatureDataset(project_root=root)
    scalers = json.loads((output / "train_scalers.json").read_text())
    coefficients = np.asarray(json.loads((output / "ridge.json").read_text())["coefficients"], np.float64)
    evaluation = _finalize_evaluation(dataset, scalers, coefficients, output)
    history = json.loads((output / "loss_curve.json").read_text())
    best = min(history, key=lambda x: x["valid"]["equal_head_standardized_huber"])
    train = dataset.prepare("train"); valid = dataset.prepare("valid_select"); final = dataset.prepare("evaluation")
    _atomic_json(output / "manifest.json", {
        "schema_version": "absolute_return_residual_feature_manifest_v1",
        "experiment_id": EXPERIMENT_ID,
        "decision": evaluation["decision"],
        "samples": {"train": len(train), "valid_select_full": len(valid), "valid_select_fixed": 100000, "evaluation": len(final)},
        "validation_steps": list(VALIDATION_STEPS),
        "best_step": best["step"],
        "best_valid_equal_head_standardized_huber": best["valid"]["equal_head_standardized_huber"],
        "best_checkpoint_sha256": _sha256(output / "best.pt"),
        "last_checkpoint_sha256": _sha256(output / "last.pt"),
        "evaluation_sha256": _sha256(output / "evaluation.json"),
        "scaler_sha256": scalers["scaler_sha256"],
        "recovered_from_existing_prediction_shards": True,
        "april_2026_or_later_read": False
    })
    print(json.dumps({"decision": evaluation["decision"], "best_step": best["step"], "metrics": evaluation["by_horizon"]}, ensure_ascii=False))
