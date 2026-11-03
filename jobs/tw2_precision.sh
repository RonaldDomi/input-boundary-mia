# TW2 (docs/inference-validation-plan.md §5, precision replicate): the 5 runnable quantile models (Chronos-2,
# Chronos-2-Synth, Chronos-Bolt, TiRex, TimesFM-2.5) on the 34 datasets with 300 targets per dataset and a NEW target
# seed (2), primary score and its two controls only. Less noisy dataset scores and an independent replicate of the
# Figure 3 numbers; reported separately. Output: outputs/tw2_precision. Est. 3-4 h.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 8:00 jobs/tw2_precision.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw2_precision.json uv run python src/measure_q.py
