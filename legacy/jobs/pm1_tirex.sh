# PM1: TiRex 1.0 and TiRex-1.1-gifteval (the real-data twin) on 48 datasets + surrogates. Est. 0.5-3 h
# (TiRex has run at 30-450 inputs/s in earlier jobs).
# Output: outputs/pm1_tirex. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 12:00 jobs/pm1_tirex.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/pm1_tirex.json uv run python src/measure_q.py
