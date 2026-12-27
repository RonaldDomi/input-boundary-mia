# NH1 (docs/nohist-plan.md) on Chronos-T5-large: datapoint targets (first 64 values, no history; S4: 10 values), one
# other datapoint as context. Scale version s1. 39 datasets. Est. 30-60 min. Output: outputs/nh1_large_s1. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/nh1_large_s1.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh1_large_s1.json uv run python src/measure_nohist.py
