# IR1 (docs/checks-plan.md, instance recovery, counterparts row 19): Chronos-T5-small fills in the hidden part of each
# target datapoint from its first 256, 128 and 64 values by its own rollout (20 sample paths); 62 datasets (NH2's 50
# and the 12 of NH3 step 2), up to 300 targets each, seed 2; distractor indices stored for the analysis.
# Est. 45-90 min on one Blackwell (about 36,000 fill-ins; the Mac smoke did 0.9 fill-ins/s with 4 samples, batches of 4). Output: outputs/ir1_small. Resumable per dataset.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/ir1_small.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/ir1_small.json uv run python src/measure_recovery.py
