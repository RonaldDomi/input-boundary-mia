# Chronos-3 study, known-exposure arm P1 (docs/c3-plan.md): Chronos-3-mini fine-tuned on planted windows at doses
# 0/1/4/16/64 (src/c3_plant.py), then the base and the planted model scored with the full battery. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 6:00 jobs/c3_plant.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/c3_plant.json uv run python src/c3_plant.py
CONFIG=jobs/c3_plant_score.json uv run python src/c3_score.py
