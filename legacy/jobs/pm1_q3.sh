# PM1, randomized testbed: Chronos-2 and the Q3 checkpoints (group A, B at 16k steps) on Q3's 19 datasets,
# target seeds 0 and 3. Est. 10 min.
# Output: outputs/pm1_q3. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:00 jobs/pm1_q3.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/pm1_q3.json uv run python src/measure_q.py
