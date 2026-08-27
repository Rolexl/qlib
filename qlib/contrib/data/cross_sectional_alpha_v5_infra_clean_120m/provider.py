"""Strict reader for the accepted source-semantics-v2 minute provider."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CATALOG_NAME = "_courage_strict_v1_qlib_catalog.json"
EXPECTED_DECISION = "PASS_SOURCE_SEMANTICS_V2_FEATURE_SEQUENCE_MATERIALIZATION"
EXPECTED_SCOPE = ("2025-04-01", "2026-04-01")


class V5ProviderError(RuntimeError):
    """Raised when the V5 source provider identity or geometry drifts."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def to_native_symbol(qlib_symbol: str) -> str:
    value = str(qlib_symbol).upper()
    if len(value) != 8 or value[:2] not in {"SH", "SZ"}:
        raise V5ProviderError(f"invalid Qlib symbol: {qlib_symbol}")
    return f"{value[2:]}.{value[:2]}"


class SourceSemanticsV2MinuteProvider:
    """Read-only float32-bin provider pinned to the corrected V2 catalog.

    The constructor verifies the catalog bytes, accepted decision, pre-April
    scope, calendar and instrument geometry.  Every accessed feature is then
    independently size-checked before it is memory mapped.
    """

    def __init__(self, root: Path, *, expected_catalog_sha256: str) -> None:
        self.root = Path(root).resolve()
        catalog_path = self.root / CATALOG_NAME
        if not catalog_path.is_file() or sha256_file(catalog_path) != str(
            expected_catalog_sha256
        ):
            raise V5ProviderError("source-semantics-v2 catalog identity drift")
        self.catalog_sha256 = str(expected_catalog_sha256)
        self.catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        if (
            self.catalog.get("decision") != EXPECTED_DECISION
            or tuple(self.catalog.get("provider_scope", ())) != EXPECTED_SCOPE
            or self.catalog.get("may_read") is not False
            or self.catalog.get("june_read") is not False
            or self.catalog.get("feature_sequence_rebuilt") is not True
        ):
            raise V5ProviderError("source-semantics-v2 provider contract drift")

        calendar_path = self.root / "calendars/1min.txt"
        instrument_path = self.root / "instruments/all.txt"
        if not calendar_path.is_file() or not instrument_path.is_file():
            raise V5ProviderError("provider calendar or instrument list absent")
        self.calendar = pd.DatetimeIndex(
            pd.to_datetime(calendar_path.read_text(encoding="utf-8").splitlines())
        )
        if (
            self.calendar.empty
            or not self.calendar.is_monotonic_increasing
            or self.calendar.has_duplicates
            or self.calendar.min() < pd.Timestamp(EXPECTED_SCOPE[0])
            or self.calendar.max() >= pd.Timestamp(EXPECTED_SCOPE[1])
        ):
            raise V5ProviderError("provider calendar escaped the accepted scope")
        lines = instrument_path.read_text(encoding="utf-8").splitlines()
        self.qlib_symbols = tuple(
            line.split("\t", 1)[0].upper() for line in lines if line
        )
        self.symbols = tuple(to_native_symbol(symbol) for symbol in self.qlib_symbols)
        self.symbol_to_position = {
            symbol: index for index, symbol in enumerate(self.symbols)
        }
        coverage = self.catalog.get("coverage", {})
        if (
            len(self.calendar) != int(coverage.get("calendar_rows", -1))
            or len(self.symbols) != int(coverage.get("instruments", -1))
            or len(self.symbol_to_position) != len(self.symbols)
        ):
            raise V5ProviderError("provider coverage geometry drift")
        self._catalog_files = {
            str(item["path"]): item
            for item in self.catalog.get("files", [])
            if item.get("kind") == "feature_bin"
        }
        if len(self._catalog_files) != int(coverage.get("bin_files", -1)):
            raise V5ProviderError("provider catalog feature-file index drift")

    def path(self, position: int, field: str) -> Path:
        if not 0 <= int(position) < len(self.qlib_symbols):
            raise V5ProviderError(f"symbol position outside provider: {position}")
        return (
            self.root
            / "features"
            / self.qlib_symbols[int(position)].lower()
            / f"{str(field).lower()}.1min.bin"
        )

    def array(self, position: int, field: str) -> np.memmap:
        path = self.path(position, field)
        expected = (len(self.calendar) + 1) * np.dtype("<f4").itemsize
        if not path.is_file() or path.stat().st_size != expected:
            raise V5ProviderError(f"Qlib feature geometry drift: {path}")
        return np.memmap(
            path,
            dtype="<f4",
            mode="r",
            offset=np.dtype("<f4").itemsize,
            shape=(len(self.calendar),),
        )

    def verify_required_fields(
        self, fields: tuple[str, ...] | list[str], *, workers: int = 16
    ) -> dict[str, Any]:
        """Hash every used bin once during governed preflight/materialization.

        Training loaders intentionally do not repeat this expensive scan.  A
        successful materialization manifest pins the resulting used-file-set
        digest together with the already-pinned provider catalog hash.
        """

        required = tuple(dict.fromkeys(str(field).lower() for field in fields))
        if not required or workers < 1:
            raise V5ProviderError("required provider-field verification is empty")
        jobs: list[tuple[str, Path, dict[str, Any]]] = []
        for position, symbol in enumerate(self.qlib_symbols):
            for field in required:
                relative = f"features/{symbol.lower()}/{field}.1min.bin"
                item = self._catalog_files.get(relative)
                if item is None:
                    raise V5ProviderError(
                        f"required bin absent from catalog: {relative}"
                    )
                jobs.append((relative, self.path(position, field), item))

        def verify(job: tuple[str, Path, dict[str, Any]]) -> tuple[str, str, int]:
            relative, path, item = job
            expected_bytes = int(item["bytes"])
            if not path.is_file() or path.stat().st_size != expected_bytes:
                raise V5ProviderError(f"required bin size drift: {path}")
            observed = sha256_file(path)
            if observed != item["sha256"]:
                raise V5ProviderError(f"required bin hash drift: {path}")
            return relative, observed, expected_bytes

        with ThreadPoolExecutor(max_workers=int(workers)) as executor:
            records = list(executor.map(verify, jobs))
        records.sort(key=lambda value: value[0])
        digest = hashlib.sha256()
        for relative, observed, size in records:
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(observed.encode("ascii"))
            digest.update(b"\0")
            digest.update(str(size).encode("ascii"))
            digest.update(b"\n")
        return {
            "provider_catalog_sha256": self.catalog_sha256,
            "fields": list(required),
            "files": len(records),
            "bytes": int(sum(record[2] for record in records)),
            "used_file_set_sha256": digest.hexdigest(),
            "actual_file_hashes_verified": True,
        }


__all__ = [
    "CATALOG_NAME",
    "EXPECTED_DECISION",
    "EXPECTED_SCOPE",
    "SourceSemanticsV2MinuteProvider",
    "V5ProviderError",
    "canonical_json",
    "sha256_file",
    "to_native_symbol",
]
