#!/usr/bin/env bash
# Wave E2: High-Resolution 3-Seed ViT-MAE (every pixel dx=0..64 + 25x25 2D checkerboard) + 2nd LLM family (Qwen2.5-0.5B).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 4:00 jobs/wave_e_cross_modal_deep.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export CROSS_MODAL_DEEP_OUT=outputs/cross_modal_deep

echo "=== Part 1: 3-seed ViT-MAE pixel-by-pixel comb (dx=0..64) + 25x25 2D checkerboard ==="
uv run python src/run_cross_modal_deep.py

echo "=== Part 2: 2nd-family LLM control (Qwen2.5-0.5B, exact + crop Mosaic Memory, 3 seeds) ==="
CONFIG=configs/text_control_qwen05b.json uv run python src/run_text_clean.py
