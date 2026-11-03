# TW5 (plan T2): TiRex-2 gifteval-pretrain vs gifteval-zs (identical configs; pretrain also saw GiftEvalPretrain) and fevbench (= TiRex-2 weights) on the 34 datasets, TA4 conditions. Est. 2-4 h.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 8:00 jobs/tw5_tirex2.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw5_tirex2.json uv run python src/measure_q.py
