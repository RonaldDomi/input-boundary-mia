# G1c: scale search on the G1 targets (src/measure_scale.py). Each target alone, binned with 193 scales from x0.35 to
# x2.8 of its own (steps of 2^(1/64)), on the base and the planted Chronos-T5-small. ~1.5M short windows per model;
# est. 20-40 min. Output: outputs/g1c_scale. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:30 jobs/g1c.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/g1c_scale.json uv run python src/measure_scale.py
