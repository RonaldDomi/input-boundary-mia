# NH1 (docs/nohist-plan.md): CoDeC as on text on Chronos-T5-small: datapoint targets (first 64 values scored, no
# history; S4: 10 values), one other datapoint as context. Scale version s2. 39 datasets. Est. 15-30 min.
# Output: outputs/nh1_small_s2. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 2:00 jobs/nh1_small_s2.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/nh1_small_s2.json uv run python src/measure_nohist.py
