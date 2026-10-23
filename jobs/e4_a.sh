# E4 (controlled contamination), group A: fine-tune Chronos-T5-small on this group's unseen datasets
# (checkpoints after 250 / 1000 / 4000 / 16000 steps), then score the original model and every checkpoint on all
# unseen datasets (this group = treated, the other = control) and 4 seen datasets (drift check).
# Outputs: outputs/ts_e4/group_a. ~1 h. Resumable: resubmit to continue.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 3:00 jobs/e4_a.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/e4_train_a.json uv run python src/finetune_ts.py
CONFIG=jobs/e4_score_a.json uv run python src/measure_ts.py
