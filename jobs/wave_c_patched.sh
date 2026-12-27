#!/usr/bin/env bash
# Wave C (GPU 1): From-scratch pretraining of compact (~19M) Patched TSFM (3 recipes x 2 seeds, 10k steps each).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 4:00 jobs/wave_c_patched.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export ARCH=patched
export OUT=outputs/from_scratch/patched
export STEPS=10000
export BATCH_SIZE=128
export LR=3e-4
export SEEDS=0,1
export RECIPES=fixed_window,random_crop,full_recipe

uv run python src/run_from_scratch.py
