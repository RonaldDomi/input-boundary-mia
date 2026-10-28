# GPU smoke test for the Q jobs: every script at tiny scale, offline (checks the environment, the cached models and
# data, and that each script writes its files). Outputs: outputs/smoke_q*. ~5 min (job 498: completed).
#   wrun submit --gpus 1 --cpus 8 --mem 32 --time 0:30 jobs/q_smoke.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/q1_sweep.smoke.json uv run python src/measure_q.py
CONFIG=jobs/q2_timesfm.smoke.json uv run python src/measure_q.py
CONFIG=jobs/q4_mechanism.smoke.json uv run python src/mechanism_q.py
CONFIG=jobs/q3_train.smoke.json uv run python src/finetune_q.py
CONFIG=jobs/q3_score.smoke.json uv run python src/measure_q.py
