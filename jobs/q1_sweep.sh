# Q1 (docs/quantile-plan.md): Chronos-2, Chronos-2-Synth, Chronos-2-small on the 34 datasets, 100 targets, 2 target
# seeds, 5 runs, 24 kinds of context (prefix shared/native/matched, groups past/hist/cov with K = 2/8/32, jitter).
# Output: outputs/ts_q1_sweep (per-step quantile losses + quantiles). ~4 h on one RTX PRO 6000 (timing check: ~150
# inputs/s for Chronos-2 120M, fp32). Resumable: resubmit to continue.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 10:00 jobs/q1_sweep.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/q1_sweep.json uv run python src/measure_q.py
