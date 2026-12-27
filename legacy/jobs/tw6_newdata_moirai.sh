# TW6, Moirai part: Moirai 1.0/1.1 (3 sizes) on the 15 new datasets, in envs/uni2ts. Output: outputs/tw6_newdata_moirai. Est. 30 min.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/tw6_newdata_moirai.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw6_newdata_moirai.json uv run --project envs/uni2ts --frozen python src/measure_q.py
