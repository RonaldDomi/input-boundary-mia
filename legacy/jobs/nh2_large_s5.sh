# NH2 on Chronos-T5-large (docs/per-model-tests.html): CoDeC's setup only (S5, up to 1,000 targets, seed 2, one
# context x 5 seeds; contexts: normal, same-part, other-dataset), the same 50 datasets and partners as the small run.
# Output: outputs/nh2_large_s5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/nh2_large_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh2_large_s5.json uv run python src/measure_nohist.py
