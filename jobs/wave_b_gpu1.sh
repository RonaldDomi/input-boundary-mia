#!/usr/bin/env bash
# Wave B (GPU 1): Health-gated 3-seed TimesFM-2.0 + Clean BOS-protected Dual-LLM Text Control
# (Pythia-160M with exact+crop Mosaic Memory arm + Pythia-410M) + 3rd-lab TimesFM Pretraining Bridge.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 6:00 jobs/wave_b_gpu1.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

echo "=== [B1-1] Health-gated 3-seed TimesFM-2.0-500m ==="
CONFIG=configs/gated_ladder_timesfm.json uv run python src/run_framing_tsfm.py

echo "=== [B1-2] Clean BOS-protected Pythia-160M (exact + crop Mosaic Memory arm, 3 seeds) ==="
CONFIG=configs/text_control_pythia160m.json uv run python src/run_text_clean.py

echo "=== [B1-3] Clean BOS-protected Pythia-410M (2nd LLM, 3 seeds) ==="
CONFIG=configs/text_control_pythia410m.json uv run python src/run_text_clean.py

echo "=== [B1-4] 3-seed Full-N Pretraining Bridge (3rd lab): TimesFM-2.0-500m ==="
CONFIG=configs/bridge_timesfm_3seed.json uv run python src/run_framing_tsfm.py
