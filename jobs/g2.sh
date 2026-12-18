# G2 (docs/positioning.html): planted documents at known doses in Pythia-70M, the text side of G1. A 20-target smoke
# run first (fails fast), then: plant (~3,600 targets of four post-Pile datasets, doses 0/1/4/16/64; ~3,800 steps of
# batch 32, half planted, half Pile background) and CoDeC scoring of the base and the planted model on the same
# targets. Est. 30-60 min. Outputs: outputs/g2_plant, outputs/g2_score. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 2:00 jobs/g2.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/g2_plant_smoke.json uv run python src/plant_text.py
CONFIG=jobs/g2_score_smoke.json uv run python src/measure_fig9.py
CONFIG=jobs/g2_plant.json uv run python src/plant_text.py
CONFIG=jobs/g2_score_base.json uv run python src/measure_fig9.py
CONFIG=jobs/g2_score_planted.json uv run python src/measure_fig9.py
