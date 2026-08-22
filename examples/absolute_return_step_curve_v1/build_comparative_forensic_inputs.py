"""Build bounded March/April forensic inputs for V1 step-2000 and epoch-1."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from qlib.contrib.data.absolute_return_direct_v1.dataset import (
    CourageStrictV1ScaledDataset,
    CourageStrictV1TorchDataset,
    _sha256_file,
)
from qlib.contrib.data.absolute_return_direct_v1.evaluate import load_targets
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move
from qlib.contrib.model.absolute_return_step_curve_v1 import (
    load_step_curve_config,
    validate_frozen_v1_identity,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    HORIZONS_V1,
    PatchTSTCourageStrictV1,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/absolute_return_step_curve_v1/config.json"
CHECKPOINT = ROOT / (
    "artifacts/absolute_return_step_curve_v1/run_v1/checkpoints/step-000002000.pt"
)
OUTPUT = ROOT / (
    "artifacts/absolute_return_step_curve_v1/run_v1/comparative_forensic_inputs"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _expected_index(raw: CourageStrictV1TorchDataset) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [
            raw.provider.calendar[raw.ends],
            np.asarray(raw.provider.qlib_symbols)[raw.symbol_positions],
        ],
        names=["datetime", "instrument"],
    )


def _forensic_frame(
    *,
    raw: CourageStrictV1TorchDataset,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    if not predictions.index.equals(_expected_index(raw)):
        raise RuntimeError("V1 prediction population/order drift")
    targets, masks, _ = load_targets(raw)
    result = pd.DataFrame(
        {
            "calendar_index": raw.ends.astype(np.int32, copy=False),
            "datetime": raw.provider.calendar[raw.ends].to_numpy(),
            "instrument": np.asarray(raw.provider.qlib_symbols)[raw.symbol_positions],
        }
    )
    for head, horizon in enumerate(HORIZONS_V1):
        prediction = predictions[f"prediction_{horizon}"].to_numpy(dtype=np.float64)
        result[f"market_prediction_{horizon}"] = 0.0
        result[f"alpha_prediction_{horizon}"] = prediction
        result[f"raw_prediction_{horizon}"] = prediction
        result[f"raw_target_{horizon}"] = targets[:, head]
        result[f"alpha_target_{horizon}"] = targets[:, head]
        result[f"valid_{horizon}"] = masks[:, head]
    if result.datetime.max() >= pd.Timestamp("2026-05-01"):
        raise RuntimeError("forensic frame reaches May/June")
    return result


def main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 8 or not torch.cuda.is_available():
        raise RuntimeError("formal comparative input build requires 8 GPUs")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    config = load_step_curve_config(CONFIG)
    identity = validate_frozen_v1_identity(config)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("global_step") != 2000
        or checkpoint.get("diagnostic_only") is not True
        or checkpoint.get("frozen_v1_identity") != identity
    ):
        raise RuntimeError("step-2000 checkpoint drift")
    provider_root = ROOT / "data/absolute_return_direct_v1/april_replay_provider"
    provider_catalog = json.loads(
        (provider_root / "_courage_strict_v1_qlib_catalog.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        provider_catalog.get("decision")
        != "PASS_V1_APRIL_REPLAY_PROVIDER_MATERIALIZATION"
        or provider_catalog.get("development_replay_scope")
        != ["2026-04-01", "2026-05-01"]
        or provider_catalog.get("may_read") is not False
        or provider_catalog.get("june_read") is not False
    ):
        raise RuntimeError("April replay provider boundary drift")
    raw_april = CourageStrictV1TorchDataset(
        provider_root=provider_root,
        start="2026-04-01",
        end="2026-05-01",
        cache_capacity=8,
    )
    replay_scalers = copy.deepcopy(checkpoint["scalers"])
    replay_scalers["provider_catalog_sha256"] = _sha256_file(
        provider_root / "_courage_strict_v1_qlib_catalog.json"
    )
    scaled_april = CourageStrictV1ScaledDataset(raw=raw_april, scalers=replay_scalers)
    row_indices = np.arange(rank, len(scaled_april), world_size, dtype=np.int64)
    loader = DataLoader(
        Subset(scaled_april, row_indices.tolist()),
        batch_size=256,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    vocabulary = json.loads(
        (provider_root / "industry_vocabulary.json").read_text(encoding="utf-8")
    )
    model = PatchTSTCourageStrictV1(industry_vocab_size=len(vocabulary)).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            moved = _move(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = _forward(model, moved).float().cpu().numpy()
            for head, horizon in enumerate(HORIZONS_V1):
                stats = checkpoint["scalers"]["targets"][str(horizon)]
                prediction[:, head] = (
                    prediction[:, head] * stats["iqr"] + stats["median"]
                )
            chunks.append(prediction)
    values = np.concatenate(chunks)
    if len(values) != len(row_indices) or not np.isfinite(values).all():
        raise RuntimeError("April step-2000 inference geometry drift")
    if rank == 0:
        if OUTPUT.exists():
            raise RuntimeError(f"immutable output exists: {OUTPUT}")
        OUTPUT.mkdir(parents=True)
        (OUTPUT / "fragments").mkdir()
    dist.barrier()
    fragment = pd.DataFrame({"row_index": row_indices})
    for head, horizon in enumerate(HORIZONS_V1):
        fragment[f"prediction_{horizon}"] = values[:, head]
    fragment.to_parquet(
        OUTPUT / "fragments" / f"april-step2000-rank-{rank:02d}.parquet",
        index=False,
        compression="zstd",
    )
    dist.barrier()
    if rank == 0:
        parts = [
            pd.read_parquet(
                OUTPUT / "fragments" / f"april-step2000-rank-{item:02d}.parquet"
            )
            for item in range(world_size)
        ]
        merged = pd.concat(parts, ignore_index=True).sort_values("row_index")
        if not np.array_equal(
            merged.row_index.to_numpy(), np.arange(len(raw_april), dtype=np.int64)
        ):
            raise RuntimeError("April rank merge identity drift")
        prediction_columns = [f"prediction_{h}" for h in HORIZONS_V1]
        april_step = pd.DataFrame(
            merged[prediction_columns].to_numpy(dtype=np.float64),
            index=_expected_index(raw_april),
            columns=prediction_columns,
        )
        raw_march = CourageStrictV1TorchDataset(
            provider_root=config.provider_root,
            start="2026-03-02",
            end="2026-04-01",
            cache_capacity=8,
        )
        sources = {
            "v1_step2000_march": (
                raw_march,
                ROOT
                / "artifacts/absolute_return_step_curve_v1/run_v1/step_2000_valid_evaluation/valid_predictions.parquet",
            ),
            "v1_step2000_april": (raw_april, april_step),
            "v1_epoch1_march": (
                raw_march,
                ROOT / "artifacts/absolute_return_direct_v1/training/valid_predictions.parquet",
            ),
            "v1_epoch1_april": (
                raw_april,
                ROOT
                / "artifacts/absolute_return_direct_v1/april_development_replay/april_predictions.parquet",
            ),
        }
        records = []
        for name, (raw, source) in sources.items():
            predictions = (
                pd.read_parquet(source) if isinstance(source, Path) else source
            )
            frame = _forensic_frame(raw=raw, predictions=predictions)
            output = OUTPUT / f"{name}.parquet"
            frame.to_parquet(output, index=False, compression="zstd")
            records.append(
                {
                    "name": name,
                    "path": str(output.relative_to(ROOT)),
                    "sha256": _sha256(output),
                    "rows": len(frame),
                    "timestamps": int(frame.calendar_index.nunique()),
                    "minimum_datetime": str(frame.datetime.min()),
                    "maximum_datetime": str(frame.datetime.max()),
                }
            )
        manifest = {
            "schema_version": "courage_strict_v1_comparative_forensic_inputs_v1",
            "decision": "PASS_BOUNDED_V1_COMPARATIVE_FORENSIC_INPUTS",
            "step2000_checkpoint_sha256": _sha256(CHECKPOINT),
            "records": records,
            "april_provider_catalog_sha256": _sha256_file(
                provider_root / "_courage_strict_v1_qlib_catalog.json"
            ),
            "training_executed": False,
            "model_selection_executed": False,
            "may_read": False,
            "june_read": False,
        }
        _atomic_json(OUTPUT / "_input_manifest.json", manifest)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
