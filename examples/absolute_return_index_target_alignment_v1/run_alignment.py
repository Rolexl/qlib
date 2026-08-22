"""Build and evaluate the non-deployable index/target alignment diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

from qlib.contrib.data.absolute_return_index_target_alignment_v1 import (
    EXPERIMENT_ID,
    build_future_index_return_overlay,
    run_alignment,
)


def main() -> None:
    root = Path.cwd().resolve()
    build_future_index_return_overlay(
        project_root=root,
        source_root=Path("/data1/lxl/workspace/datasets/.tmp/dataset/base_data/822"),
        output_root=root / "data" / EXPERIMENT_ID / "future_index_returns",
    )
    result = run_alignment(root)
    output = root / "artifacts" / EXPERIMENT_ID
    output.mkdir(parents=True, exist_ok=True)
    if (output / "evaluation.json").exists():
        raise RuntimeError("alignment evaluation already exists")
    (output / "evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"alignment_gate": result["alignment_gate"]}, indent=2))


if __name__ == "__main__":
    main()
