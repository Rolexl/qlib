from pathlib import Path

import pytest

from examples.cross_sectional_rank_audit_v1.verify_rank_experiment_surfaces import verify


def test_all_formal_rank_experiments_have_uniform_surfaces() -> None:
    root = Path(__file__).resolve().parents[2]
    if not (
        root
        / "artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/training_120m/manifest.json"
    ).is_file():
        pytest.skip("governed local Rank artifacts are intentionally not committed")
    result = verify()
    assert result == {
        "decision": "PASS_UNIFORM_RANK_DOCUMENT_AND_INFERENCE_SURFACES",
        "experiments_verified": 6,
        "canonical_prediction_files_verified": 18,
        "unread_cutoff": "2026-04-01",
    }
