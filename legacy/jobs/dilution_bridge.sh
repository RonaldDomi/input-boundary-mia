# Dilution Bridge ("What Counts as a Copy?" dilution bridge):
# Chronos-T5-small (exact, crop, scale_jitter, tsmixup, dilution_5pct) + Chronos-3-small (exact, crop,
# patch_aligned_crop, tsmixup, dilution_5pct) on universal 2026 unseen pool. Est. ~25 min on 1 GPU. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:30 jobs/dilution_bridge.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/dilution_c3.json uv run python src/run_framing_tsfm.py
CONFIG=jobs/dilution_t5.json uv run python src/run_framing_tsfm.py
