# TA3 (docs/tsfmaudit-plan.md, section 12, diagnostic D1, added after TA1): TA1 with each series' LAST 152 values
# instead of TSFMAudit's first 152 (same series, same conditions). Output: outputs/ta3_late. Est. 30 min.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 2:00 jobs/ta3_late.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/ta3_late.json uv run python src/measure_ta.py
