# NH2 smoke test: 4 datasets x 4 targets (part datasets, a GIFT one, a local in-domain one). ~2 min.
#   wrun submit --gpus 1 --cpus 8 --mem 32 --time 0:20 jobs/nh2_smoke.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/nh2_smoke.json uv run python src/measure_nohist.py
