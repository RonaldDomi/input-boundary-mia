# ReCaLL / Con-ReCall prefixes on Chronos-T5-base: every target with a fixed non-member and a fixed member prefix
# (jobs/recall_map.json, docs/recall-prefix-map.html), 5 sets x 2 shapes. NH2's datasets and targets.
# Output: outputs/prefix_base. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:00 jobs/prefix_base.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/prefix_base.json uv run python src/measure_prefix.py
