#!/usr/bin/env bash
# Fix Job 1 (~15m GPU): Clean Per-Model Released Audits (7 models) + Fixed TimesFM Short-Series Blind-Spot Hunt.
# Fixes Bug #1 (per-model metadata/model_labels.csv, drop 0-member taxi_1h, deterministic MD5 seeds, RunRecord on Moirai)
# and Bug #4 (TimesFM finite-mask NaN normalization on left-padded short series).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 0:45 jobs/fix_released_and_blindspots.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export RELEASED_AUDIT_OUT=outputs/released_audit_v2
export THEORY_BLIND_OUT=outputs/theory_and_blindspots
export ONLY_BLINDSPOTS=1

echo "=== 1/3: Main 6 Released TSFMs (per-model labels, exact DeLong CIs, per-pair breakdown) ==="
uv run python src/run_released_audit_v2.py

echo "=== 2/3: Moirai-1.1-R-base Released Audit (per-model labels + RunRecord) ==="
envs/uni2ts/.venv/bin/python src/run_released_audit_moirai.py

echo "=== 3/3: Released Blind-Spot Hunt Part B (per-model labels + fixed TimesFM NaN norm; keeps clean Part A Dirichlet) ==="
uv run python src/run_theory_and_blindspots.py

echo "=== 4/4: Recompute stats_repair_summary.txt ==="
uv run python src/stats_repair.py
