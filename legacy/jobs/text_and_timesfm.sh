# Healthy Pythia-160M text anchor (LR health gate + 3 seeds + dual control) +
# TimesFM-2.0-500M (Google, patch-32 sawtooth, 3 seeds). Est. ~35 min on 1 GPU. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 2:00 jobs/text_and_timesfm.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/text_anchor_pythia160m.json uv run python src/run_framing_text.py
CONFIG=jobs/ladder_timesfm.json uv run python src/run_framing_tsfm.py
