#!/usr/bin/env bash
# Wave D4: Mechanistic Dissection (Layer Comb, LoRA/Freeze-Stem, Overlapping Conv Stem Fix, Unlearning Bypass & Shift Shield).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 2:30 jobs/wave_d_mech_security.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export MECH_SEC_OUT=outputs/mech_and_security

uv run python src/run_mech_and_security.py
