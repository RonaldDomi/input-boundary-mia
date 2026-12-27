#!/usr/bin/env bash
# Fix Job 5 (~4.5h GPU): Equal-Effective-Batch (eff_bs=64 via grad_accum) + Fixed cosine_lr Scaling Laws
# for Chronos-T5 (base/large), Chronos-3 (mini/small/base/large), and Moirai-1.1 (large).
# Reuses already-clean sizes that ran at bs=64 with lr>=1e-6 and passed the <5% drift gate!
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 7:00 jobs/fix_scaling_laws.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export SCALING_LAWS_OUT=outputs/scaling_laws_clean

mkdir -p "$SCALING_LAWS_OUT"
# Reuse sizes that ALREADY ran at bs=64, lr>=1e-6, AND passed the <5% drift gate cleanly
for keep in chronos-t5-tiny chronos-t5-mini chronos-t5-small chronos-3-tiny moirai-1.1-R-small moirai-1.1-R-base; do
  if [ -f "outputs/scaling_laws/$keep/summary_all.csv" ] && [ ! -f "$SCALING_LAWS_OUT/$keep/summary_all.csv" ]; then
    mkdir -p "$SCALING_LAWS_OUT/$keep"
    cp "outputs/scaling_laws/$keep"/*.csv "$SCALING_LAWS_OUT/$keep/"
  fi
done

echo "=== 1/2: Chronos-T5 & Chronos-3 Scaling Laws (eff_bs=64, fixed cosine_lr) ==="
uv run python src/run_scaling_laws.py

echo "=== 2/2: Moirai-1.1 Scaling Laws (eff_bs=64, fixed cosine_lr, RunRecord) ==="
envs/uni2ts/.venv/bin/python src/run_scaling_laws_moirai.py
