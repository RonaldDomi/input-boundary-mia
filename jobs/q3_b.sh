# Q3 (controlled contamination, docs/quantile-plan.md), group B: fine-tune Chronos-2 (120M) on half of the series
# (and the first 80% of their values) of group B's 7 unseen datasets; checkpoints after 250 / 1,000 / 4,000 / 16,000
# steps; then score the original model and every checkpoint on the 14 unseen datasets (this group = treated, the
# other = control), rideshare and 4 seen datasets (drift). Outputs: outputs/ts_q3/group_b. ~2-3 h. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 6:00 jobs/q3_b.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/q3_train_b.json uv run python src/finetune_q.py
CONFIG=jobs/q3_score_b.json uv run python src/measure_q.py
