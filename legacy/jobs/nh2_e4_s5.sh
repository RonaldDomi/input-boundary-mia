# NH2 E4 run (docs/nohist-plan.md, NH2): Chronos-T5-small and its E4 fine-tunes (group A, group B, 16k steps) with the
# NH2 scoring (S5, up to 1,000 targets, seed 2, 5 seeds, global and same-part contexts), NH1-E4's 16 datasets.
# Est. 30-60 min. Output: outputs/nh2_e4_s5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/nh2_e4_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh2_e4_s5.json uv run python src/measure_nohist.py
