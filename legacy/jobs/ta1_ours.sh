# TA1 (docs/tsfmaudit-plan.md v1, section 5): our score on TSFMAudit's pool (data/ta_pool, src/ta_pool.py) for
# Chronos-Bolt-base, TiRex and TimesFM-2.0: 137 datasets x <=50 series, 5 runs, 5 prefix conditions (shared only for
# Bolt and TiRex). Output: outputs/ta1_ours. About 0.5 M forecasts; est. < 1 h on one RTX PRO 6000. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 2:00 jobs/ta1_ours.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/ta1_ours.json uv run python src/measure_ta.py
