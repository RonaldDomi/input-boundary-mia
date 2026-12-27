# Released-Model Framing-Shift Check across 6 released models (Chronos-T5-small/large,
# Chronos-3-large, Chronos-Bolt-base, Chronos-2-Synth control, TimesFM-2.0) on 2026 twin pairs + short fixed-origin series.
# Est. ~12 min on 1 GPU.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 0:45 jobs/released_framing.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/released_framing.json uv run python src/run_framing_released.py
