# Timing check before the full Q jobs: one dataset (m4_hourly), 100 targets, all conditions, with the full jobs'
# batch sizes, for Chronos-2 and TimesFM-2.5. Outputs: outputs/smoke_q_bench. ~10 min.
#   wrun submit --gpus 1 --cpus 8 --mem 32 --time 0:30 jobs/q_bench.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
time CONFIG=jobs/q_bench_q1.json uv run python src/measure_q.py
time CONFIG=jobs/q_bench_q2.json uv run python src/measure_q.py
