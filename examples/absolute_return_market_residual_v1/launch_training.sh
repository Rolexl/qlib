#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${project_root}"
export LD_LIBRARY_PATH="${project_root}/.venv/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

exec "${project_root}/.venv/bin/torchrun" \
  --standalone \
  --nproc_per_node=8 \
  examples/absolute_return_market_residual_v1/run_training.py \
  --project-root "${project_root}" \
  --batch-size 256 \
  --workers 8
