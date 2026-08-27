#!/usr/bin/env python3
"""Read-only Stable-Rank selector audit for frozen V8A--V8D artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v8_objective_study import (
    StableSelectorSpec,
    checkpoint_block_summary,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/cross_sectional_alpha_v8_objective_study/stable_selector_audit_v1"
DOCS = ROOT / "docs/cross_sectional_alpha_v8_objective_study"
VERSIONS = (
    ("V8A", "cross_sectional_alpha_v8a_rank_target_120m"),
    ("V8B", "cross_sectional_alpha_v8b_listwise_120m"),
    ("V8C", "cross_sectional_alpha_v8c_softrank_120m"),
    ("V8D", "cross_sectional_alpha_v8d_lambdarank_120m"),
)
SPEC = StableSelectorSpec()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def selectable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("selectable") is True
        and float(row["valid_daily_rank_ic"]) > 0.0
    ]


def pick_tail_first(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        selectable(rows),
        key=lambda row: (
            float(row["valid_top20_minus_middle"]),
            float(row["valid_top10_minus_middle"]),
            -int(row["global_step"]),
        ),
    )


def pick_max_rank(rows: list[dict[str, Any]], *, require_top20_guard: bool) -> dict[str, Any] | None:
    candidates = selectable(rows)
    if require_top20_guard:
        candidates = [
            row for row in candidates if float(row["valid_top20_minus_middle"]) >= 0.0
        ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (float(row["valid_daily_rank_ic"]), -int(row["global_step"])),
    )


def candidate_row(version: str, kind: str, row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {
            "version": version,
            "candidate_kind": kind,
            "step": None,
            "rank_ic": None,
            "top10_minus_middle": None,
            "top20_minus_middle": None,
            "checkpoint_state_available": False,
        }
    step = int(row["global_step"])
    return {
        "version": version,
        "candidate_kind": kind,
        "step": step,
        "rank_ic": float(row["valid_daily_rank_ic"]),
        "top10_minus_middle": float(row["valid_top10_minus_middle"]),
        "top20_minus_middle": float(row["valid_top20_minus_middle"]),
        "checkpoint_state_available": step in {
            int(row.get("formal_best_step", -1)), int(row.get("formal_latest_step", -1))
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sources: list[dict[str, Any]] = []
    proxy_rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    block_frames: list[pd.DataFrame] = []
    histories: dict[str, list[dict[str, Any]]] = {}

    for version, experiment in VERSIONS:
        run = ROOT / "artifacts" / experiment / "run_v1/training_120m"
        curve_path = run / "loss_curve.json"
        daily_path = run / "best_select_valid_daily_metrics.csv"
        history = json.loads(curve_path.read_text())
        histories[version] = history
        selected_rows = [row for row in history if row.get("selected_best") is True]
        if len(selected_rows) != 1:
            raise RuntimeError(f"{version} January history has no unique selected best")
        formal_best = int(selected_rows[0]["global_step"])
        formal_latest = max(int(row["global_step"]) for row in history)
        for row in history:
            row["formal_best_step"] = formal_best
            row["formal_latest_step"] = formal_latest
        tail = pick_tail_first(history)
        if int(tail["global_step"]) != formal_best:
            raise RuntimeError(f"{version} Tail-first selector reproduction drift")
        proxy_rows.extend(
            (
                candidate_row(version, "formal_tail_first", tail),
                candidate_row(
                    version,
                    "aggregate_max_overall_rank_ic",
                    pick_max_rank(history, require_top20_guard=False),
                ),
                candidate_row(
                    version,
                    "aggregate_max_rank_ic_with_top20_guard",
                    pick_max_rank(history, require_top20_guard=True),
                ),
            )
        )
        daily = pd.read_csv(daily_path)
        summary, blocks = checkpoint_block_summary(daily, step=formal_best, spec=SPEC)
        summary.update(
            {
                "version": version,
                "experiment_id": experiment,
                "formal_selector": "Tail-first",
                "full_stable_rank_reselection_status": (
                    "NOT_IDENTIFIABLE_INTERMEDIATE_DAILY_PREDICTIONS_AND_WEIGHTS_NOT_SAVED"
                ),
            }
        )
        gate_rows.append(summary)
        blocks.insert(0, "version", version)
        block_frames.append(blocks)
        for path in (curve_path, daily_path):
            sources.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )

    proxy = pd.DataFrame(proxy_rows)
    gates = pd.DataFrame(gate_rows)
    blocks = pd.concat(block_frames, ignore_index=True)
    proxy.to_csv(OUT / "aggregate_selector_proxy_candidates.csv", index=False)
    gates.to_csv(OUT / "original_best_stable_gate.csv", index=False)
    blocks.to_csv(OUT / "original_best_block_metrics.csv", index=False)

    figure, axes = plt.subplots(4, 4, figsize=(19, 16), constrained_layout=True)
    for row_index, (version, _) in enumerate(VERSIONS):
        frame = pd.DataFrame(histories[version]).sort_values("global_step")
        steps = frame["global_step"].to_numpy()
        original = proxy.loc[
            proxy["version"].eq(version) & proxy["candidate_kind"].eq("formal_tail_first")
        ].iloc[0]
        guarded = proxy.loc[
            proxy["version"].eq(version)
            & proxy["candidate_kind"].eq("aggregate_max_rank_ic_with_top20_guard")
        ].iloc[0]
        panels = (
            ("valid_daily_rank_ic", "January daily Rank IC", 1.0),
            ("valid_top20_minus_middle", "January Top20-Middle (bp)", 1e4),
            ("valid_top10_minus_middle", "January Top10-Middle (bp)", 1e4),
        )
        for column_index, (field, title, scale) in enumerate(panels):
            axis = axes[row_index, column_index]
            axis.plot(steps, frame[field].to_numpy(dtype=float) * scale, marker="o", ms=3)
            axis.axhline(0.0, color="black", linewidth=0.8)
            axis.axvline(int(original["step"]), color="tab:red", linestyle="--", label="Tail-first")
            if pd.notna(guarded["step"]):
                axis.axvline(
                    int(guarded["step"]), color="tab:green", linestyle=":", label="Aggregate rank proxy"
                )
            axis.set_title(f"{version} {title}")
            axis.set_xlabel("supervised update step")
            axis.grid(alpha=0.2)
            if row_index == 0 and column_index == 0:
                axis.legend(fontsize=8)
        axis = axes[row_index, 3]
        axis.plot(steps, frame["train_total"], label="Train total")
        axis.plot(steps, frame["valid_total"], label="Valid total")
        axis.axvline(int(original["step"]), color="tab:red", linestyle="--")
        axis.set_title(f"{version} Train/Valid objective")
        axis.set_xlabel("supervised update step")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle(
        "V8A-V8D checkpoint-selector curves (January selection only)", fontsize=16
    )
    curve_path = OUT / "V8_CHECKPOINT_SELECTOR_CURVES.png"
    figure.savefig(curve_path, dpi=160)
    plt.close(figure)
    shutil.copyfile(curve_path, DOCS / curve_path.name)

    summary = {
        "schema_version": "cross_sectional_alpha_v8_stable_selector_audit_v1",
        "status": "READ_ONLY_PARTIAL_SELECTOR_AUDIT_COMPLETE",
        "selector_spec": SPEC.to_dict(),
        "formal_v8_results_overwritten": False,
        "optimizer_updates": 0,
        "february_or_later_read": False,
        "april_or_later_read": False,
        "full_stable_rank_reselection": (
            "NOT_IDENTIFIABLE_INTERMEDIATE_DAILY_PREDICTIONS_AND_WEIGHTS_NOT_SAVED"
        ),
        "available_conclusions": {
            row["version"]: {
                "formal_best_step": int(row["step"]),
                "formal_best_passes_stable_gate": bool(row["eligible"]),
                "formal_best_robust_rank_score": float(row["robust_rank_score"]),
            }
            for row in gate_rows
        },
    }
    atomic_json(OUT / "audit_summary.json", summary)

    output_names = (
        "aggregate_selector_proxy_candidates.csv",
        "original_best_stable_gate.csv",
        "original_best_block_metrics.csv",
        "V8_CHECKPOINT_SELECTOR_CURVES.png",
        "audit_summary.json",
    )
    outputs = [
        {
            "path": name,
            "bytes": (OUT / name).stat().st_size,
            "sha256": sha256(OUT / name),
        }
        for name in output_names
    ]
    atomic_json(
        OUT / "manifest.json",
        {
            **summary,
            "sources": sources,
            "outputs": outputs,
            "documentation_curve_sha256": sha256(DOCS / curve_path.name),
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
