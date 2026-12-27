#!/usr/bin/env bash
# Wave D3: Combined Realistic Pretraining Recipe (crop + TSMixup + dilution) + Multi-Phase Ensemble MIA (3 seeds x 3 labs).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 4:30 jobs/wave_d_combined_recipe.sh
set -euo pipefail
cd /home/coder/codec-ts
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export COMBINED_RECIPE_OUT=outputs/combined_recipe

uv run python src/run_combined_recipe.py
