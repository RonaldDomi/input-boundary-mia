#!/usr/bin/env bash
# Wave B (GPU 0): Uniform <5% health-gated 3-seed ladders (Chronos-3, Moirai-1.1) +
# 3-seed full-N pretraining bridges (Chronos-3, Chronos-T5) with held-out forecasting utility.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 5:30 jobs/wave_b_gpu0.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

echo "=== [B0-1] Health-gated 3-seed Chronos-3-small ==="
CONFIG=configs/gated_ladder_c3.json uv run python src/run_framing_tsfm.py

echo "=== [B0-2] Health-gated 3-seed Moirai-1.1-R-base ==="
CONFIG=configs/gated_ladder_moirai.json envs/uni2ts/.venv/bin/python src/run_framing_moirai.py

echo "=== [B0-3] 3-seed Full-N Pretraining Bridge: Chronos-3-small ==="
CONFIG=configs/bridge_c3_3seed.json uv run python src/run_framing_tsfm.py

echo "=== [B0-4] 3-seed Full-N Pretraining Bridge: Chronos-T5-small ==="
CONFIG=configs/bridge_t5_3seed.json uv run python src/run_framing_tsfm.py
