#!/usr/bin/env bash
# Wave F: Theorem 2 Falsifiable Dirichlet-Kernel Crop-Width Proof (W=1..64 on Chronos-3)
#       + Real-World Released-Model Blind-Spot Hunt (Index-0 boundaries, Ultra-short <=256 series,
#         and per-dataset Phase-Blind FFT @ 1/P scan on Chronos-T5-large 710M, C3-large, TimesFM-2.0, C2-Synth).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 2:30 jobs/wave_f_theory_and_blindspots.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export THEORY_BLIND_OUT=outputs/theory_and_blindspots

uv run python src/run_theory_and_blindspots.py
