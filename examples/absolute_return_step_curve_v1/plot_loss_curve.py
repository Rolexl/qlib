"""Plot the frozen V1 step-curve Train/Valid standardized Huber history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

plt.switch_backend("Agg")


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "artifacts/absolute_return_step_curve_v1/run_v1/validation_step_curve.json"
)
DEFAULT_OUTPUT = (
    ROOT / "docs/absolute_return_step_curve_v1/TRAIN_VALID_LOSS_CURVE.png"
)


def load_curve(path: Path) -> list[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("loss-curve input must be a non-empty list")
    required = {
        "global_step",
        "train_cumulative_equal_head_standardized_huber",
        "valid_equal_head_standardized_huber",
    }
    if any(not required.issubset(record) for record in records):
        raise ValueError("loss-curve record schema drift")
    steps = [int(record["global_step"]) for record in records]
    if any(left >= right for left, right in zip(steps, steps[1:], strict=False)):
        raise ValueError("loss-curve steps must be strictly increasing")
    return records


def plot_curve(records: list[dict[str, Any]], output: Path) -> None:
    steps = [int(record["global_step"]) for record in records]
    train = [
        float(record["train_cumulative_equal_head_standardized_huber"])
        for record in records
    ]
    valid = [
        float(record["valid_equal_head_standardized_huber"])
        for record in records
    ]
    best_position = min(range(len(valid)), key=valid.__getitem__)

    figure, axis = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    axis.plot(
        steps,
        train,
        marker="o",
        linewidth=2,
        label="Train cumulative standardized Huber",
    )
    axis.plot(
        steps,
        valid,
        marker="o",
        linewidth=2,
        label="Full March Valid standardized Huber",
    )
    axis.scatter(
        [steps[best_position]],
        [valid[best_position]],
        color="crimson",
        marker="*",
        s=180,
        zorder=5,
        label=(
            f"Best Valid: step {steps[best_position]} / "
            f"{valid[best_position]:.6f}"
        ),
    )
    axis.axvline(4416, color="gray", linestyle="--", linewidth=1.2, label="Epoch 1 end")
    axis.set_title("Frozen V1 step diagnostic (not grouped-clocks)")
    axis.set_xlabel("Global optimizer step")
    axis.set_ylabel("Equal-head standardized Huber")
    axis.grid(True, alpha=0.25)
    axis.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    records = load_curve(args.input.resolve())
    plot_curve(records, args.output.resolve())


if __name__ == "__main__":
    main()
