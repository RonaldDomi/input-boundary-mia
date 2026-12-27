# PM1: Moirai-1.0-R-base on 48 datasets + surrogates, in envs/uni2ts. Est. 0.5-1 h.
# Output: outputs/pm1_moirai. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/pm1_moirai.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/pm1_moirai.json uv run --project envs/uni2ts --frozen python src/measure_q.py
