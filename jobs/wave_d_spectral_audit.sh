#!/usr/bin/env bash
# Wave D2: Phase-Blind Spectral Auditing (FFT @ 1/P), Low-Dose Boost (1/4/16/64), & Real Benchmark Contamination.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:30 jobs/wave_d_spectral_audit.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export SPECTRAL_AUDIT_OUT=outputs/spectral_audit

uv run python src/run_spectral_audit.py
