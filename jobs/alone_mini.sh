# Target alone (no context) on Chronos-T5-mini: clean log-probs + Min-K%++ statistics + 10 noisy neighbours at six
# noise strengths (docs/next-plan.html). NH2's datasets and targets. Output: outputs/alone_mini. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:45 jobs/alone_mini.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/alone_mini.json uv run python src/measure_alone.py
