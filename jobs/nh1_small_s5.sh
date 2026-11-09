# NH1 S5 (docs/nohist-plan.md): CoDeC as on text on Chronos-T5-small: datapoint targets (first 64 values scored, no
# history; S4: 10 values), one other datapoint as context. Scale version s5 (independent: context and target each on their own scale). 39 datasets. Est. 15-30 min.
# Output: outputs/nh1_small_s5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 2:00 jobs/nh1_small_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh1_small_s5.json uv run python src/measure_nohist.py
