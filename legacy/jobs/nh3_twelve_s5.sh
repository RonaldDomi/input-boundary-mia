# NH3 step 2 (docs/checks-plan.md): Chronos-T5-small, S5, the NH2 set-up on the twelve datasets fetched after NH2 and
# never scored (eight 2026 twins of member sources, quitobench, sg_carpark, energinet, usgs). Up to 1,000 targets per
# dataset, 5 context draws, 4 conditions (no same_part: no part columns). Est. 5-10 min. Output: outputs/nh3_twelve_s5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:45 jobs/nh3_twelve_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh3_twelve_s5.json uv run python src/measure_nohist.py
