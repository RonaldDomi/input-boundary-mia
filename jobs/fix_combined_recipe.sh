#!/usr/bin/env bash
# Fix Job 4 (~2h GPU): Copy-Matched 100% Full-Epoch Combined Pretraining Recipe (Bug #2: removes 3500-step cap!).
# Both `crop_only` and `combined_full` see exact 64 window copies on all dose=64 members (ZERO truncation).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 3:30 jobs/fix_combined_recipe.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export COMBINED_RECIPE_OUT=outputs/combined_recipe_clean

uv run python src/run_combined_recipe.py
