# E5 (mechanism): per window, decoder cross-attention and encoder attention mass on the context, representation
# shift of the own history, KL / entropy of the predicted distributions, copy score. Chronos-T5-small and -large,
# and small after fine-tuning on group A / group B (needs jobs/e4_a.sh and jobs/e4_b.sh first).
# Output: outputs/ts_e5_mechanism. ~45 min. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 2:00 jobs/e5_mechanism.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/e5_mechanism.json uv run python src/mechanism_ts.py
