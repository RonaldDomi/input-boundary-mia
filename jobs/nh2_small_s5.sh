# NH2 main run (docs/nohist-plan.md, NH2): Chronos-T5-small, scale S5, up to 1,000 targets per dataset (seed 2), one
# context in front x 5 seeds, global and same-part contexts, 50 datasets (NH1's 39 + 7 added + 4 twins of seen sources).
# Est. 20-40 min. Output: outputs/nh2_small_s5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/nh2_small_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh2_small_s5.json uv run python src/measure_nohist.py
