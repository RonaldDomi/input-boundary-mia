# Fig. 9 (and the data for Fig. 3, 8a, 9b): per-token log-probs of Pythia-1.4B on the
# 9 ablation datasets, 1000 targets each (Colonial Memories: 693), 5 runs, context of
# 1-4 examples and 128-8192 characters, float32. Writes outputs/fig9/pythia-1.4b/.
# Takes ~4 h on one RTX PRO 6000 (smoke job 56: 19,500 tokens/s, ~286M tokens).
# Resumable: shards already written are skipped, so after a timeout just submit again.
#
# Needs the prefetched cache (ws uv run python src/prefetch.py). Submit from the repo root:
#   wrun submit --gpus 1 --cpus 4 --mem 32 --time 6:00 jobs/fig9.sh
# Tiny version (Pythia-70M, 2 datasets, 20 targets; ~1 min):
#   CONFIG=jobs/fig9.smoke.json sh jobs/fig9.sh              (Mac)
#   set CONFIG below to jobs/fig9.smoke.json, then submit     (GPU; jobs get no environment)
set -eu

export HF_HUB_OFFLINE=1             # everything comes from the prefetched cache; fail instead of downloading
export TORCH_DISABLE_NATIVE_JIT=1   # torch 2.14 compiles some ops with Triton, which needs a C compiler;
                                    # the job image has none: use the standard CUDA kernels instead
export CONFIG="${CONFIG:-jobs/fig9.json}"

exec uv run python src/measure_fig9.py
