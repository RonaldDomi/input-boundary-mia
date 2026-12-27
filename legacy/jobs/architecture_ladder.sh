# 3-seed Multi-Family Architecture Ladder (Chronos-T5-small, Chronos-Bolt-small, Chronos-3-small).
# Est. ~25 min on 1 GPU. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:30 jobs/architecture_ladder.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/ladder_bolt.json uv run python src/run_framing_tsfm.py
CONFIG=jobs/ladder_c3.json uv run python src/run_framing_tsfm.py
CONFIG=jobs/ladder_t5.json uv run python src/run_framing_tsfm.py
