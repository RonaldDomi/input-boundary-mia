# Chronos-3 study, released models (docs/c3-plan.md): every window of the five contrast tables (outputs/c3_windows) scored
# by nine models (Chronos-3 large/base/small/mini/tiny, Chronos-2-Synth, Chronos-Bolt-base, Chronos-2, Chronos-2-small),
# tier 2 on chronos-3-large, chronos-3-mini and Synth. Long job; resumable per (model, contrast).
#   wrun submit --gpus 1 --cpus 8 --mem 128 --time 16:00 jobs/c3_released.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/c3_released.json uv run python src/c3_score.py
