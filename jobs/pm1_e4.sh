# PM1, randomized testbed: Chronos-T5-small and the E4 checkpoints (group A, B at 16k steps) on E4's 18 datasets,
# target seeds 0 and 3. Est. 10 min.
# Output: outputs/pm1_e4. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:00 jobs/pm1_e4.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/pm1_e4.json uv run python src/measure_ts.py
