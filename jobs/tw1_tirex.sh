# TW1 (docs/inference-validation-plan.md, T2): twin test TiRex 1.0 vs TiRex-1.1-gifteval on the 34 datasets
# (100 targets, seeds 0 and 1, 5 runs; matched/native prefixes as TA4). Output: outputs/tw1_tirex. Est. 2-3 h.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 5:00 jobs/tw1_tirex.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw1_tirex.json uv run python src/measure_q.py
