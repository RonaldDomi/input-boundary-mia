# ES1 (jobs/make_dn_configs.py): target-edit sweep, the time-series neighbour test. No context; each NH2 target alone,
# raw and with value 32 moved by -2 ... +2 standard deviations. Chronos-T5-small (~5 min) then -large (~40 min).
# Output: outputs/es1_edits. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:30 jobs/es1_edits.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/es1_edits.json uv run python src/measure_nohist.py
