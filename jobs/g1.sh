# G1 (docs/positioning.html): planted series at known doses in Chronos-T5-small, then scoring of the base and the
# planted model on the same targets. Plant: ~7,500 NH2 targets of ten non-member datasets, series by coin flip into
# doses 0/1/4/16/64; ~4,000 steps of batch 64 (half planted, half background). Score: NH2 set-up + edits + planting
# check. Est. 30-60 min. Outputs: outputs/g1_plant, outputs/g1_score. Resumable (training restarts if no final).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 2:30 jobs/g1.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/g1_plant.json uv run python src/plant_ts.py
CONFIG=jobs/g1_score.json uv run python src/measure_nohist.py
