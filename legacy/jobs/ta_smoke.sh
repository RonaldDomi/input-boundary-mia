# Smoke test for the TSFMAudit comparison on the GPU: TA1 on 3 pool datasets, 1 run (jobs/ta1_ours.smoke.json).
# Output: outputs/smoke_ta1. ~2 min.
#   wrun submit --gpus 1 --cpus 8 --mem 32 --time 0:20 jobs/ta_smoke.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/ta1_ours.smoke.json uv run python src/measure_ta.py
