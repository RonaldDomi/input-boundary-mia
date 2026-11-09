# NH1 (docs/nohist-plan.md) on E4: Chronos-T5-small and its randomized fine-tunes (group A, group B, 16k steps), 16
# datasets (E4's 18 minus m3_monthly and hierarchical_sales: no usable datapoints), the four scale versions one after
# the other. Est. 30-60 min. Outputs: outputs/nh1_e4_s1..s4. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 3:00 jobs/nh1_e4.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
for v in s1 s2 s3 s4; do
  CONFIG=jobs/nh1_e4_$v.json uv run python src/measure_nohist.py
done
