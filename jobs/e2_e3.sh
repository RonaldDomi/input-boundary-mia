# E2 (natural sweep: 5 Chronos-T5 sizes, 2 target seeds, 5 runs, 7 kinds of context) and
# E3 (within-series time split on in-domain datasets). Outputs: outputs/ts_e2_sweep, outputs/ts_e3_split.
# ~1.5 h on one RTX PRO 6000. Resumable: resubmit to continue.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 4:00 jobs/e2_e3.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/e2_sweep.json uv run python src/measure_ts.py
CONFIG=jobs/e3_split.json uv run python src/measure_ts.py
