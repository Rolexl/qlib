"""Rebind the fixed V1 preprocessing statistics to the accepted V2 provider."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from qlib.contrib.data.absolute_return_direct_v1.dataset import scaler_sha256


ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT / "examples/absolute_return_continuous_v1/config_pit_10_15_v1.json"
V2_PROVIDER = ROOT / "data/absolute_return_direct_v1/qlib_provider_source_semantics_v2"
OUTPUT = (
    ROOT
    / "artifacts/absolute_return_source_semantics_v2/fixed_v1_scalers"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )


def main() -> None:
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    provider_sha = sha256_file(V2_PROVIDER / "_courage_strict_v1_qlib_catalog.json")
    result: dict[str, Any] = {
        "provider_catalog_sha256": provider_sha,
        "scalers": {},
    }
    for origin, spec in config["origins"].items():
        source = ROOT / spec["accepted_scaler"]
        if sha256_file(source) != spec["accepted_scaler_file_sha256"]:
            raise RuntimeError(f"V1 scaler drift: {origin}")
        value = json.loads(source.read_text(encoding="utf-8"))
        original_stats = {
            key: value[key]
            for key in ("dynamic", "slow", "targets", "dynamic_order", "slow_order", "horizons")
        }
        value["provider_catalog_sha256"] = provider_sha
        value.pop("scaler_sha256", None)
        value["scaler_sha256"] = scaler_sha256(value)
        if original_stats != {
            key: value[key]
            for key in ("dynamic", "slow", "targets", "dynamic_order", "slow_order", "horizons")
        }:
            raise RuntimeError(f"scaler statistics changed: {origin}")
        destination = OUTPUT / origin / "train_scalers.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(canonical(value), encoding="utf-8")
        result["scalers"][origin] = {
            "path": destination.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(destination),
            "source_path": source.relative_to(ROOT).as_posix(),
            "source_sha256": sha256_file(source),
            "statistics_byte_equivalent_after_identity_removal": True,
        }
    manifest = OUTPUT / "_manifest.json"
    manifest.write_text(canonical(result), encoding="utf-8")
    print(canonical(result), end="")


if __name__ == "__main__":
    main()
