#!/usr/bin/env python3
"""Verify the curated cross-sectional audit surface without importing research code."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("audit_manifest.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify() -> dict[str, object]:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if value.get("audit_identity") != "cross_sectional_rank_audit_v1":
        raise RuntimeError("unexpected audit identity")

    failures: list[str] = []
    seen: set[str] = set()
    for item in value.get("files", []):
        relative = item["path"]
        if relative in seen:
            failures.append(f"duplicate path: {relative}")
            continue
        seen.add(relative)
        path = (ROOT / relative).resolve()
        try:
            path.relative_to(ROOT.resolve())
        except ValueError:
            failures.append(f"path escapes repository: {relative}")
            continue
        if not path.is_file():
            failures.append(f"missing file: {relative}")
            continue
        actual = sha256_file(path)
        if actual != item["sha256"]:
            failures.append(
                f"sha256 mismatch: {relative}: expected={item['sha256']} actual={actual}"
            )

    if failures:
        raise RuntimeError("audit manifest verification failed:\n" + "\n".join(failures))
    return {
        "decision": "PASS_AUDIT_MANIFEST_IDENTITY_AND_SHA256",
        "files_verified": len(seen),
        "unread_cutoff": value["boundaries"]["unread_cutoff"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2, sort_keys=True))

