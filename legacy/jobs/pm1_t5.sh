# PM1: Chronos-T5-large (log-prob) on 48 datasets + surrogates. Est. 1-1.5 h.
# Output: outputs/pm1_t5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 4:00 jobs/pm1_t5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/pm1_t5.json uv run python src/measure_ts.py
