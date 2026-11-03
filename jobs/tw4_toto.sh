# TW4 (plan T3): Toto-2.0-2.5B base vs -FT (released before/after fine-tune) on the 34 datasets, TA4 conditions. The unexposed control (fresh new-source data) is scored separately. Est. 2-4 h.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 8:00 jobs/tw4_toto.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw4_toto.json uv run python src/measure_q.py
