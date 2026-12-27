#!/usr/bin/env bash
# Wave E3: Ultra-High-Resolution Curves (every integer step 0..192, 101-pt T5 scale, 15x33 495-cell heatmaps).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 2:30 jobs/wave_e_highres_curves.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HIGHRES_OUT=outputs/highres_curves

echo "=== Part 1: Main env (Chronos-T5, Chronos-3, TimesFM-2.0, Chronos-Bolt) ==="
uv run python src/run_highres_curves.py

echo "=== Part 2: uni2ts env (Moirai-1.1 193-step integer comb) ==="
envs/uni2ts/.venv/bin/python src/run_highres_curves_moirai.py
