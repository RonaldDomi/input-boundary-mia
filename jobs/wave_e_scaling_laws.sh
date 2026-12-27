#!/usr/bin/env bash
# Wave E1: Model-Size Scaling Laws (Chronos-T5 8M->710M, Chronos-3 tiny->large, Moirai small->large; <5% drift gated).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 9:00 jobs/wave_e_scaling_laws.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export SCALING_LAWS_OUT=outputs/scaling_laws

echo "=== Part 1: Chronos-T5 (5 sizes) & Chronos-3 (5 sizes) ==="
uv run python src/run_scaling_laws.py

echo "=== Part 2: Moirai-1.1 (3 sizes, envs/uni2ts) ==="
envs/uni2ts/.venv/bin/python src/run_scaling_laws_moirai.py
