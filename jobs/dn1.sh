# DN1 (jobs/make_dn_configs.py): does denoising help? Chronos-T5-small, the NH2 set-up (one context in front, 5 draws)
# with a centred moving average of 5 or 15 values on the target, the context, or both. Six configs in a row,
# each about 4-6 min. Outputs: outputs/dn1_<target|context|both>_w<5|15>. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:30 jobs/dn1.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
for v in both_w5 both_w15 target_w5 target_w15 context_w5 context_w15; do
  CONFIG=jobs/dn1_$v.json uv run python src/measure_nohist.py
done
