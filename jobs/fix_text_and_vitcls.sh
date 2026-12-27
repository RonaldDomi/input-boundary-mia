#!/usr/bin/env bash
# Fix Job 3 (~45m GPU): Strictly <5% Gated Pythia-410M & Qwen2.5-0.5B (eff_bs=64, fixed cosine_lr, low LR grid, deduped corpora)
# + ViT-cls log-ratio trace check. Leaves already-clean Pythia-160M (<5% gated) untouched.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:30 jobs/fix_text_and_vitcls.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

echo "=== 1/3: Pythia-410M (<5% gated, eff_bs=64, low LR grid) ==="
CONFIG=configs/fix_pythia410m.json uv run python src/run_text_clean.py

echo "=== 2/3: Qwen2.5-0.5B (<5% gated, eff_bs=64, low LR grid) ==="
CONFIG=configs/fix_qwen05b.json uv run python src/run_text_clean.py

echo "=== 3/3: ViT-cls log-ratio trace check ==="
ONLY_VIT_CLS=1 CROSS_MODAL_OUT=outputs/cross_modal uv run python src/run_cross_modal_vision_audio.py
