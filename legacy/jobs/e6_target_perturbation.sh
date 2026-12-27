# E6: perturb the target itself (Gaussian noise of 2 / 5 / 10% of the own history's spread, no context; Noisy
# Neighbors / MERLIN-style baseline) and store per-step predictive mean/std for Min-K%++. 5 sizes, 2 seeds, 3 runs.
# Output: outputs/ts_e6_target_perturbation. ~30 min. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 2:00 jobs/e6_target_perturbation.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/e6_target_perturbation.json uv run python src/measure_ts.py
