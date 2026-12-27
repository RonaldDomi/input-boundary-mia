#!/usr/bin/env bash
# Wave D1 (Cross-Modal Universal Law): Vision (ViT-MAE + ViT-base, p=16) + Audio (AST, stride=10).
# Launches immediately on GPU slot 4 (making 4/4 active GPUs, leaving 3 GPUs free for labmates).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 2:00 jobs/wave_d_cross_modal.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export CROSS_MODAL_OUT=outputs/cross_modal

uv run python src/run_cross_modal_vision_audio.py
