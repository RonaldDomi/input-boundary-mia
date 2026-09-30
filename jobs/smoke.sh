# GPU smoke test: GPU visible, all datasets and Pythia-1.4B load offline, Fig. 1
# reproduces (+15.01), and throughput in float32 / TF32 / bf16 with an estimate of
# the full Fig. 9 job. Writes outputs/smoke/run-*.json. Takes ~5 minutes.
#
# Before the first submit, on the workspace: ws uv sync, HF login, ws uv run python src/prefetch.py
# Submit from the repo root:
#   wrun submit --gpus 1 --cpus 4 --mem 32 --time 0:20 jobs/smoke.sh
set -eu

export HF_HUB_OFFLINE=1   # everything comes from the prefetched cache; fail instead of downloading
export TORCH_DISABLE_NATIVE_JIT=1   # torch 2.14 compiles some ops with Triton, which needs a C compiler;
                                   # the job image has none: use the standard CUDA kernels instead
export MODEL="${MODEL:-EleutherAI/pythia-1.4b}"
export OUT="${OUT:-outputs/smoke}"

exec uv run python src/smoke.py
