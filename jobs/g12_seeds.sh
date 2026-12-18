# G1 and G2 with two more seeds (review: three seeds): new coin flips (group_seed) and training orders (seed) for the
# planted series in Chronos-T5-small and the planted documents in Pythia-70M; same targets as seed 0. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 6:00 jobs/g12_seeds.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for k in 1 2; do
  CONFIG=jobs/g1_plant_s$k.json uv run python src/plant_ts.py
  CONFIG=jobs/g1_score_s$k.json uv run python src/measure_nohist.py
  CONFIG=jobs/g2_plant_s$k.json uv run python src/plant_text.py
  CONFIG=jobs/g2_score_planted_s$k.json uv run python src/measure_fig9.py
done
