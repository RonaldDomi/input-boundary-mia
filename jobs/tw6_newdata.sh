# TW6 (plan §4, T3, T5): every main-env model on the 15 new datasets (8 additions, 7 fresh; USGS failed to fetch),
# same targets/conditions as TA4. Output: outputs/tw6_newdata. Est. 1.5-2.5 h (TiRex-2 is slow). Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 8:00 jobs/tw6_newdata.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw6_newdata.json uv run python src/measure_q.py
