#!/usr/bin/env python3
"""Materialize same-signal industry future-return medians before April."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import CrossSectionalRawDataset
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v2/config.json"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def save_array(path: Path, value: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(temporary, path)


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    v1_path = ROOT / config["immutable_v1_inputs"]["v1_config"]
    if sha256_file(v1_path) != config["immutable_v1_inputs"]["v1_config_sha256"]:
        raise RuntimeError("V1 identity drift")
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    segments = [tuple(config["time_protocol"]["train"]), tuple(config["time_protocol"]["select_valid"])]
    segments += [tuple(value) for value in config["time_protocol"]["temporal_transfer"].values()]
    first = CrossSectionalRawDataset(config_path=v1_path, start=segments[0][0], end=segments[0][1], horizon=120)
    calendar_rows = len(first.provider.calendar)
    vocab = int(first.provider.catalog["coverage"]["industry_vocabulary"])
    centers = np.full((calendar_rows, vocab), np.nan, dtype=np.float32)
    counts = np.zeros((calendar_rows, vocab), dtype=np.int32)
    segment_rows = []
    for start, end in segments:
        raw = first if (start, end) == segments[0] else CrossSectionalRawDataset(config_path=v1_path, start=start, end=end, horizon=120)
        end_parts, industry_parts, target_parts = [], [], []
        positions = raw.symbol_positions
        boundaries = np.r_[0, np.flatnonzero(np.diff(positions)) + 1, len(positions)]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            position = int(positions[left])
            ends = raw.ends[left:right]
            arrays = raw._arrays(position)
            industry = np.asarray(arrays["industry_id"][ends], dtype=np.int16)
            target = np.asarray(arrays["label_return_120"][ends], dtype=np.float32)
            legal = (industry > 0) & (industry < vocab) & np.isfinite(target)
            if legal.any():
                end_parts.append(ends[legal]); industry_parts.append(industry[legal]); target_parts.append(target[legal])
        frame = pd.DataFrame({
            "calendar_index": np.concatenate(end_parts),
            "industry_id": np.concatenate(industry_parts),
            "target": np.concatenate(target_parts),
        })
        grouped = frame.groupby(["calendar_index", "industry_id"], sort=False)["target"].agg(["median", "count"]).reset_index()
        row = grouped["calendar_index"].to_numpy(dtype=np.int64)
        col = grouped["industry_id"].to_numpy(dtype=np.int64)
        centers[row, col] = grouped["median"].to_numpy(dtype=np.float32)
        counts[row, col] = grouped["count"].to_numpy(dtype=np.int32)
        segment_rows.append({"start": start, "end": end, "samples": len(frame), "industry_time_cells": len(grouped)})
    output = ROOT / config["roots"]["v2_overlay_root"]
    output.mkdir(parents=True, exist_ok=True)
    save_array(output / "industry_label_median_120.npy", centers)
    save_array(output / "industry_label_count_120.npy", counts)
    files = [
        {"path": name, "sha256": sha256_file(output / name), "bytes": (output / name).stat().st_size}
        for name in ("industry_label_median_120.npy", "industry_label_count_120.npy")
    ]
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_industry_center_overlay_v1",
        "decision": "PASS_V2_INDUSTRY_CENTER_OVERLAY",
        "v2_config_sha256": sha256_file(CONFIG),
        "v1_config_sha256": sha256_file(v1_path),
        "calendar_rows": calendar_rows,
        "industry_vocabulary": vocab,
        "segments": segment_rows,
        "files": files,
        "april_or_later_read": False,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
