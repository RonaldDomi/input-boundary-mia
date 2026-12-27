# IR1 smoke test (docs/checks-plan.md, instance recovery): 3 datasets x 4 targets x 2 context lengths, 4 samples. ~2 min.
#   wrun submit --gpus 1 --cpus 8 --mem 32 --time 0:20 jobs/ir1_smoke.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/ir1_smoke.json uv run python src/measure_recovery.py
