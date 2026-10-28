# Q2 (docs/quantile-plan.md): TimesFM-2.5 on the 34 datasets, 100 targets, 2 target seeds, 5 runs, 11 kinds of
# context (prefix native/matched, 384 and 1,024 values, jitter). Then Q4 (attention of Chronos-2 and -Synth to
# their context, 30 targets per dataset). Outputs: outputs/ts_q2_timesfm, outputs/ts_q4_mechanism.
# ~2 h on one RTX PRO 6000 (timing check: ~70 inputs/s for TimesFM-2.5, fp32). Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 5:00 jobs/q2_timesfm.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/q2_timesfm.json uv run python src/measure_q.py
CONFIG=jobs/q4_mechanism.json uv run python src/mechanism_q.py
