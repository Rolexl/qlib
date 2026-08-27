from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    V5EvaluationError,
    select_checkpoint,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    canonical_json,
    sha256_file,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import SignalLossConfig
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    IMPLEMENTATION_PATHS,
    V5ExecutionError,
    artifact_file_identities,
    bitwise_deterministic_policy,
    close_v5_array_cache,
    enable_bitwise_deterministic_execution,
    exact_tree_equal,
    formal_prediction_columns,
    forward_zero_supervision_signal,
    implementation_code_identity,
    load_formal_config,
    make_train_loader,
    model_inputs,
    no_selectable_checkpoint_manifest,
    plot_training_curves,
    reset_loader_generator,
    seed_process,
    validate_outcome_audit,
    validate_terminal_training_output,
    validation_losses,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
MATERIALIZATION_CONFIG = (
    ROOT
    / "examples/cross_sectional_alpha_v5_infra_clean_120m/materialization_config.json"
)


def test_exact_tree_equal_handles_checkpoint_numpy_and_tensor_state() -> None:
    left = {
        "tensor": torch.tensor([1.0, 2.0]),
        "numpy": np.asarray([1, 2], dtype=np.uint32),
        "nested": ("x", [3, None]),
    }
    right = {
        "tensor": left["tensor"].clone(),
        "numpy": left["numpy"].copy(),
        "nested": ("x", [3, None]),
    }
    assert exact_tree_equal(left, right)
    right["numpy"][1] = 7
    assert not exact_tree_equal(left, right)


def test_close_v5_array_cache_releases_exact_provider_geometry(
    tmp_path: Path,
) -> None:
    arrays: dict[str, np.memmap] = {}
    for index in range(46):
        path = tmp_path / f"field_{index}.bin"
        arrays[str(index)] = np.memmap(path, dtype="<f4", mode="w+", shape=(2,))
    raw = SimpleNamespace(_cache=OrderedDict([(7, arrays)]))
    evidence = close_v5_array_cache(raw)  # type: ignore[arg-type]
    assert evidence == {"symbols_closed": 1, "memmaps_closed": 46}
    assert not raw._cache
    assert all(array._mmap.closed for array in arrays.values())


class _KeywordDropoutModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dropout = torch.nn.Dropout(0.5)
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, values: torch.Tensor, **_: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout(values[:, -1]))


def _keyword_batch(device: torch.device, rank: int) -> dict[str, torch.Tensor]:
    rows, lookback = 3, 2
    values = (
        torch.arange(rows * lookback * 2, dtype=torch.float32, device=device)
        .reshape(rows, lookback, 2)
        .add_(rank)
    )
    return {
        "values": values,
        "available": torch.ones_like(values, dtype=torch.bool),
        "missing": torch.zeros_like(values, dtype=torch.bool),
        "padding": torch.zeros((rows, lookback), dtype=torch.bool, device=device),
        "minute_index": torch.zeros((rows, lookback), dtype=torch.long, device=device),
        "session_index": torch.zeros((rows, lookback), dtype=torch.long, device=device),
        "slow_values": torch.zeros((rows, 5), device=device),
        "slow_available": torch.ones((rows, 5), dtype=torch.bool, device=device),
        "industry_id": torch.zeros(rows, dtype=torch.long, device=device),
        "target_observed": torch.zeros(rows, dtype=torch.bool),
    }


def _zero_then_supervised_worker(
    rank: int, world: int, init_method: str, output: str, backend: str
) -> None:
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(
        backend, rank=rank, world_size=world, init_method=init_method
    )
    try:
        torch.manual_seed(9)
        model = _KeywordDropoutModel().to(device)
        ddp = DistributedDataParallel(
            model, device_ids=[rank] if backend == "nccl" else None
        )
        batch = _keyword_batch(device, rank)
        rng_before = torch.get_rng_state().clone()
        state_before = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        result = forward_zero_supervision_signal(ddp, batch, device=device)
        assert result["global_observed_rows"] == 0
        assert ddp.training
        assert torch.equal(rng_before, torch.get_rng_state())
        assert all(
            torch.equal(value, state_before[name])
            for name, value in model.state_dict().items()
        )
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.01)
        optimizer.zero_grad(set_to_none=True)
        prediction = ddp(**model_inputs(batch, device))
        prediction.square().mean().backward()
        optimizer.step()
        torch.save(
            {name: value.detach().cpu() for name, value in model.state_dict().items()},
            Path(output) / f"{backend}_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_formal_config_freezes_topology_loss_selector_and_terminal_gates() -> None:
    configured_root = Path(
        json.loads(CONFIG.read_text(encoding="utf-8"))["roots"]["project_root"]
    ).resolve()
    if configured_root != CONFIG.parents[2]:
        pytest.skip("formal governed root is not this clean review worktree")
    config = load_formal_config(
        CONFIG, verify_data_inputs=False, verify_implementation=False
    )
    assert config["model"]["identity"].startswith("V5_HierarchicalTinyPatchTST")
    assert config["features"]["v3_reconstructed_features_used"] is False
    assert config["training"]["logical_update"] == "one_complete_supervised_signal_time"
    assert config["training"]["selection"]["constraint_operator"] == "gt"
    assert config["training"]["cublas_workspace_config"] == ":4096:8"
    assert config["training"]["torch_deterministic_algorithms"] is True
    assert config["training"]["torch_deterministic_warn_only"] is False
    assert config["training"]["cudnn_benchmark"] is False
    assert config["training"]["bitwise_exact_resume"] is True
    assert config["training"]["distributed_execution"] == {
        "ddp": {
            "broadcast_buffers": True,
            "find_unused_parameters": False,
            "gradient_as_bucket_view": False,
            "static_graph": False,
            "bucket_cap_mb": 25,
            "init_sync": True,
        },
        "fresh_resume_reducer_priming": {
            "enabled": True,
            "applicable_only_to": [
                "fresh_probe_replay",
                "formal_training_resume",
            ],
            "forbidden_for": [
                "fresh_probe_reference",
                "formal_training_fresh_start",
                "runtime_profile_same_process_rewind",
            ],
            "forward_backward_passes": 2,
            "synthetic_rows_per_rank": 1,
            "lookback": 480,
            "dynamic_channels": 12,
            "slow_channels": 5,
            "precision": "BF16",
            "train_mode": True,
            "synthetic_input_identity": (
                "zero_values_available_true_missing_false_padding_false_"
                "indices_zero_industry_zero"
            ),
            "synthetic_backward_objective": "sum_all_two_head_outputs_fp32",
            "optimizer_steps": 0,
            "scheduler_steps": 0,
            "sampler_advances": 0,
            "consumed_signal_clock_advances": 0,
            "supervised_update_clock_advances": 0,
            "clear_grad_set_to_none": True,
            "restore_checkpoint_and_rank_rng_after_priming": True,
            "post_restore_full_checkpoint_tree_exact": True,
            "require_rebuilt_buckets": True,
            "require_model_state_unchanged": True,
            "require_optimizer_state_empty": True,
            "require_all_gradients_none": True,
        },
        "optimizer": {"name": "AdamW", "foreach": False, "fused": False},
        "gradient_clip_foreach": False,
        "resumable_checkpoint_requires_mature_reducer": True,
    }
    assert config["runtime_profile"]["fresh_process_resume_probe"] == {
        "path": (
            "artifacts/cross_sectional_alpha_v5_infra_clean_120m/"
            "run_v1/fresh_resume_probe_v2/manifest.json"
        ),
        "decision": "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE",
    }
    assert config["authority"] == {
        "preflight": True,
        "same_population_baselines": True,
        "sanity": True,
        "runtime_profile": True,
        "fresh_resume_probe": True,
        "single_120m_training": True,
        "february_march_frozen_transfer": True,
        "multi_horizon": False,
        "april_or_later_read": False,
        "refit_strategy_backtest_trading_remote_push": False,
    }
    names = {value["name"] for value in config["terminal_gate"]["requirements"]}
    assert names == {
        "all_segments_rank_lower_positive",
        "all_segments_full_population_top20_positive",
        "rank_increment_vs_exact_population_ridge",
        "top20_increment_vs_exact_population_ridge",
        "all_segments_top20_observed_coverage_safe",
    }
    comparators = config["evaluation"]["comparators"]
    assert set(comparators) == {"same_population_Ridge"}
    assert comparators["same_population_Ridge"]["population_policy"] == "exact"


def _write_temporary_formal_config(tmp_path: Path, value: dict[str, object]) -> Path:
    root = tmp_path / "project"
    path = root / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    value["roots"] = {**value["roots"], "project_root": str(root)}  # type: ignore[index]
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda value: value["authority"].pop("fresh_resume_probe"),
            "terminal boundary",
        ),
        (
            lambda value: value["authority"].__setitem__(  # type: ignore[union-attr]
                "april_or_later_read", True
            ),
            "terminal boundary",
        ),
        (
            lambda value: value["runtime_profile"].pop(  # type: ignore[union-attr]
                "fresh_process_resume_probe"
            ),
            "runtime-profile contract",
        ),
        (
            lambda value: value["runtime_profile"][  # type: ignore[index]
                "fresh_process_resume_probe"
            ].__setitem__("decision", "FAIL"),
            "runtime-profile contract",
        ),
        (
            lambda value: value["training"]["distributed_execution"][  # type: ignore[index]
                "ddp"
            ].__setitem__("static_graph", True),
            "distributed execution contract",
        ),
        (
            lambda value: value["training"]["distributed_execution"][  # type: ignore[index]
                "fresh_resume_reducer_priming"
            ].__setitem__("forward_backward_passes", 1),
            "distributed execution contract",
        ),
    ],
)
def test_formal_config_rejects_authority_or_fresh_resume_contract_drift(
    tmp_path: Path,
    mutation: object,
    match: str,
) -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    mutation(value)  # type: ignore[operator]
    path = _write_temporary_formal_config(tmp_path, value)
    with pytest.raises(V5ExecutionError, match=match):
        load_formal_config(path, verify_data_inputs=False, verify_implementation=False)


def test_formal_config_implementation_closure_pins_fresh_resume_runner(
    tmp_path: Path,
) -> None:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    root = tmp_path / "project"
    assert len(IMPLEMENTATION_PATHS) == 18
    assert IMPLEMENTATION_PATHS["fresh_resume_runner"].endswith(
        "/fresh_resume_probe.py"
    )
    identities: dict[str, dict[str, str]] = {}
    for index, (label, relative) in enumerate(IMPLEMENTATION_PATHS.items()):
        source = root / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(f"{label}:{index}\n".encode())
        identities[label] = {
            "path": relative,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    value["implementation_code_sha256"] = identities
    path = _write_temporary_formal_config(tmp_path, value)
    loaded = load_formal_config(
        path, verify_data_inputs=False, verify_implementation=True
    )
    normalized, _ = implementation_code_identity(loaded, root, verify=True)
    assert normalized["fresh_resume_runner"] == identities["fresh_resume_runner"]

    (root / IMPLEMENTATION_PATHS["fresh_resume_runner"]).write_bytes(b"tampered\n")
    with pytest.raises(V5ExecutionError, match="implementation code byte drift"):
        load_formal_config(path, verify_data_inputs=False, verify_implementation=True)


def test_bitwise_deterministic_execution_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    previous_enabled = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    try:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        evidence = enable_bitwise_deterministic_execution(config)
        assert evidence == {
            "cublas_workspace_config": ":4096:8",
            "torch_deterministic_algorithms": True,
            "torch_deterministic_warn_only": False,
            "cudnn_benchmark": False,
            "bitwise_exact_resume": True,
        }
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        with pytest.raises(V5ExecutionError, match="CUBLAS_WORKSPACE_CONFIG"):
            enable_bitwise_deterministic_execution(config)
    finally:
        torch.use_deterministic_algorithms(
            previous_enabled, warn_only=previous_warn_only
        )
        torch.backends.cudnn.benchmark = previous_benchmark


def test_rank_constraint_is_strictly_positive_in_formal_config() -> None:
    selection = json.loads(CONFIG.read_text(encoding="utf-8"))["training"]["selection"]
    row = {
        "global_step": 250,
        "supervised_update_step": 250,
        "valid_daily_rank_ic": 0.0,
        "valid_top20_minus_middle": 1.0,
        "valid_top10_minus_middle": 1.0,
    }
    with pytest.raises(V5EvaluationError, match="no checkpoint"):
        select_checkpoint([row], selection)


def test_preregistered_seed_is_not_rank_offset_when_requested() -> None:
    seed_process(20260831, rank=7, identical_model_seed=True)
    first = np.random.random(4)
    seed_process(20260831, rank=0, identical_model_seed=True)
    second = np.random.random(4)
    np.testing.assert_array_equal(first, second)


def test_dataloader_iterator_uses_separate_generator_from_model_rng() -> None:
    class _Dataset(torch.utils.data.Dataset[dict[str, torch.Tensor]]):
        def __init__(self) -> None:
            self.raw = type("Raw", (), {"ends": np.repeat([1, 2], 4)})()

        def __len__(self) -> int:
            return 8

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            return {"index": torch.tensor(index)}

    _, loader = make_train_loader(
        _Dataset(),  # type: ignore[arg-type]
        world_size=1,
        rank=0,
        seed=20260822,
        workers=0,
        prefetch_factor=2,
    )
    reset_loader_generator(loader)
    before = torch.get_rng_state().clone()
    next(iter(loader))
    assert torch.equal(before, torch.get_rng_state())


def test_real_outcome_audit_manifest_fixture_uses_nested_boundaries() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    materialization = json.loads(MATERIALIZATION_CONFIG.read_text(encoding="utf-8"))
    audit_path = ROOT / config["sanity"]["outcome_audit_manifest"]["path"]
    if not audit_path.is_file():
        pytest.skip("governed outcome-audit artifact is intentionally not committed")
    path, manifest = validate_outcome_audit(
        ROOT,
        config["sanity"]["outcome_audit_manifest"],
        materialization_config=materialization,
    )
    assert path.name == "manifest.json"
    assert manifest["execution"]["model_training"] is False
    assert manifest["execution"]["april_or_later_read"] is False
    assert manifest["scope"]["april_or_later_read"] is False


def test_outcome_audit_rejects_missing_nested_execution_field(tmp_path: Path) -> None:
    governed = (
        ROOT
        / "artifacts/cross_sectional_alpha_v5_infra_clean_120m/"
        "outcome_population_audit_v1/manifest.json"
    )
    if not governed.is_file():
        pytest.skip("governed outcome-audit artifact is intentionally not committed")
    manifest = json.loads(governed.read_text(encoding="utf-8"))
    manifest["execution"].pop("april_or_later_read")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = {
        "path": "manifest.json",
        "sha256": digest,
        "decision": manifest["decision"],
    }
    materialization = {"inputs": {"outcome_population_audit_manifest": dict(spec)}}
    with pytest.raises(V5ExecutionError, match="audit gate failed"):
        validate_outcome_audit(tmp_path, spec, materialization_config=materialization)


def _loss_frame(unobserved_score: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "calendar_index": [10] * 5,
            "symbol_position": np.arange(5),
            "prediction_scaled": [0.0, 0.1, 0.2, 0.3, unobserved_score],
            "industry_prediction_scaled": [0.0, 0.05, 0.1, 0.15, unobserved_score],
            "residual_prediction_scaled": [0.0, 0.05, 0.1, 0.15, 0.0],
            "target_scaled": [0.0, 0.1, 0.2, 0.3, 0.0],
            "industry_target_scaled": [0.0, 0.05, 0.1, 0.15, 0.0],
            "residual_target_scaled": [0.0, 0.05, 0.1, 0.15, 0.0],
            "target_percentile": [0.0, 1 / 3, 2 / 3, 1.0, 0.0],
            "price_outcome_observed": [True, True, True, True, False],
        }
    )


def test_validation_loss_ignores_unobserved_target_but_keeps_population_count() -> None:
    loss = SignalLossConfig.from_mapping(
        json.loads(CONFIG.read_text(encoding="utf-8"))["loss"]
    )
    first = validation_losses(_loss_frame(-1000), scalers={}, config=loss)
    second = validation_losses(_loss_frame(1000), scalers={}, config=loss)
    assert first == second
    assert first["population_rows"] == 5
    assert first["observed_rows"] == 4


def test_prediction_export_requires_full_mask_and_component_fields() -> None:
    frame = pd.DataFrame(
        {
            "calendar_index": [1],
            "symbol_position": [2],
            "date": ["2026-01-05"],
            "industry_id": [3],
            "prediction": [0.1],
            "industry_prediction": [0.04],
            "residual_prediction": [0.06],
            "target": [np.nan],
            "industry_target": [np.nan],
            "residual_target": [np.nan],
            "raw_target": [np.nan],
            "raw_price_outcome_observed": [False],
            "target_observed": [False],
            "signal_population_member": [True],
            "price_outcome_observed": [False],
            "execution_state": ["TARGET_SUSPENDED"],
            "minute_slot": [5],
            "turnover_t1": [10.0],
            "market_cap_log": [20.0],
        }
    )
    exported = formal_prediction_columns(frame)
    assert len(exported) == 1
    assert np.isnan(exported.loc[0, "raw_target"])
    assert not exported.loc[0, "price_outcome_observed"]


def test_loss_figures_are_unsmoothed_and_byte_identical_in_docs(tmp_path: Path) -> None:
    history = [
        {
            "global_step": step,
            "supervised_update_step": step,
            **{
                f"{role}_{name}": float(step + offset)
                for role, offset in (("train", 0), ("valid", 1))
                for name in (
                    "total",
                    "final_huber",
                    "industry_huber",
                    "residual_huber",
                    "pairwise",
                )
            },
        }
        for step in (250, 500)
    ]
    artifact = tmp_path / "artifact"
    docs = tmp_path / "docs"
    hashes = plot_training_curves(
        history, best_step=250, artifact_root=artifact, documentation_root=docs
    )
    assert set(hashes) == {
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    }
    for name in hashes:
        assert (artifact / name).read_bytes() == (docs / name).read_bytes()


def test_no_selectable_checkpoint_is_terminal_before_transfer() -> None:
    manifest = no_selectable_checkpoint_manifest(
        config_sha256="a" * 64,
        implementation_code_identity_sha256="f" * 64,
        training_contract_sha256="b" * 64,
        latest_checkpoint_sha256="c" * 64,
        loss_curve_sha256="d" * 64,
        curve_hashes={"curve.png": "e" * 64},
        supervised_update_step=500,
        consumed_signal_count=510,
        zero_supervision_signals=10,
        runtime_seconds=1.0,
    )
    assert manifest["decision"] == "FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP"
    assert manifest["transfer_periods_read"] == []
    assert manifest["best_step"] is None
    assert manifest["april_or_later_read"] is False


def test_terminal_training_reuse_validates_docs_and_implementation_mapping(
    tmp_path: Path,
) -> None:
    output, documentation = tmp_path / "training", tmp_path / "docs"
    output.mkdir()
    documentation.mkdir()
    for name, value in {
        "training_contract.json": b"contract\n",
        "latest.pt": b"checkpoint\n",
        "loss_curve.json": b"[]\n",
    }.items():
        (output / name).write_bytes(value)
    curve_hashes = {}
    for name in (
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    ):
        payload = name.encode()
        (output / name).write_bytes(payload)
        (documentation / name).write_bytes(payload)
        curve_hashes[name] = sha256_file(output / name)
    (documentation / "TRAINING_REPORT.md").write_text("terminal\n", encoding="utf-8")
    implementation = {"execution": {"path": "execution.py", "sha256": "f" * 64}}
    implementation_digest = hashlib.sha256(canonical_json(implementation)).hexdigest()
    manifest = no_selectable_checkpoint_manifest(
        config_sha256="a" * 64,
        implementation_code_identity_sha256=implementation_digest,
        training_contract_sha256=sha256_file(output / "training_contract.json"),
        latest_checkpoint_sha256=sha256_file(output / "latest.pt"),
        loss_curve_sha256=sha256_file(output / "loss_curve.json"),
        curve_hashes=curve_hashes,
        supervised_update_step=500,
        consumed_signal_count=510,
        zero_supervision_signals=10,
        runtime_seconds=1.0,
    )
    manifest["implementation_code_sha256"] = implementation
    deterministic = bitwise_deterministic_policy()
    manifest["environment"] = {
        "python": "test",
        **{
            name: value
            for name, value in deterministic.items()
            if name != "bitwise_exact_resume"
        },
    }
    manifest["deterministic_execution"] = deterministic
    manifest["documentation_artifact_sha256"] = {
        name: sha256_file(documentation / name)
        for name in (
            "TRAINING_REPORT.md",
            "TRAIN_VALID_LOSS_CURVE.png",
            "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        )
    }
    manifest["files"] = artifact_file_identities(output)
    (output / "manifest.json").write_bytes(canonical_json(manifest))
    reused = validate_terminal_training_output(
        output,
        documentation,
        config_sha256="a" * 64,
        implementation_code_identity_sha256=implementation_digest,
        terminal_decisions=("FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP",),
    )
    assert reused["transfer_periods_read"] == []
    changed = json.loads(json.dumps(manifest))
    changed["deterministic_execution"]["torch_deterministic_algorithms"] = False
    (output / "manifest.json").write_bytes(canonical_json(changed))
    with pytest.raises(V5ExecutionError, match="runtime environment evidence"):
        validate_terminal_training_output(
            output,
            documentation,
            config_sha256="a" * 64,
            implementation_code_identity_sha256=implementation_digest,
            terminal_decisions=("FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP",),
        )
    (output / "manifest.json").write_bytes(canonical_json(manifest))
    (documentation / "TRAINING_REPORT.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(V5ExecutionError, match="documentation byte drift"):
        validate_terminal_training_output(
            output,
            documentation,
            config_sha256="a" * 64,
            implementation_code_identity_sha256=implementation_digest,
            terminal_decisions=("FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP",),
        )


def test_gloo_zero_forward_then_supervised_update_is_safe(tmp_path: Path) -> None:
    rendezvous = tmp_path / "gloo_rendezvous"
    mp.spawn(
        _zero_then_supervised_worker,
        args=(2, f"file://{rendezvous}", str(tmp_path), "gloo"),
        nprocs=2,
        join=True,
    )
    first = torch.load(tmp_path / "gloo_0.pt", weights_only=False)
    second = torch.load(tmp_path / "gloo_1.pt", weights_only=False)
    for name in first:
        assert torch.equal(first[name], second[name])


@pytest.mark.skipif(
    os.environ.get("RUN_CROSS_SECTIONAL_V5_NCCL_SMOKE") != "1",
    reason="explicit two-GPU zero-then-supervised NCCL smoke only",
)
def test_nccl_zero_forward_then_supervised_update_is_safe(tmp_path: Path) -> None:
    assert torch.cuda.device_count() >= 2
    rendezvous = tmp_path / "nccl_rendezvous"
    mp.spawn(
        _zero_then_supervised_worker,
        args=(2, f"file://{rendezvous}", str(tmp_path), "nccl"),
        nprocs=2,
        join=True,
    )
    first = torch.load(tmp_path / "nccl_0.pt", weights_only=False)
    second = torch.load(tmp_path / "nccl_1.pt", weights_only=False)
    for name in first:
        assert torch.equal(first[name], second[name])
