# G1b: split the G1 planting check. On the base and the planted Chronos-T5-small, each G1 target scored alone, after
# its own 512-value history (the training example), alone but binned with that history's scale, after only its last
# 64 history values, and after another target's history. Inference only, est. 10 min. Output: outputs/g1b_split.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:45 jobs/g1b.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/g1b_split.json uv run python src/measure_nohist.py
