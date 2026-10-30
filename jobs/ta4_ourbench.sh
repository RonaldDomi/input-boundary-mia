# TA4 (docs/tsfmaudit-plan.md, section 12, diagnostic D2, added after TA1): Chronos-Bolt, TiRex and TimesFM-2.0 on
# OUR benchmark (the 34 datasets and targets of Q1/E2, 2 target seeds, 5 runs; matched and native prefixes).
# Output: outputs/ta4_ourbench. Est. 1 h.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/ta4_ourbench.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/ta4_ourbench.json uv run python src/measure_q.py
