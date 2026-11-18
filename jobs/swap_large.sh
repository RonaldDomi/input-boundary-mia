# Prefix swap on Chronos-T5-large: every target with 10 fixed prefixes, five foreign sources each as member and
# non-member data (jobs/make_swap_configs.py). NH2's datasets and targets. Output: outputs/swap_large. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/swap_large.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/swap_large.json uv run python src/measure_prefix.py
