# GPU smoke test for CoDeC on Chronos-T5: GPU visible, all time-series datasets and the five Chronos-T5 sizes
# load offline, the Mac's numbers reproduce, throughput per size. Writes outputs/ts_smoke/run-*.json. ~10 minutes.
#
# Before the first submit, on the workspace: ws uv sync, ws uv run python src/prefetch.py
# Submit from the repo root:
#   wrun submit --gpus 1 --cpus 4 --mem 32 --time 0:30 jobs/ts_smoke.sh
set -eu

export HF_HUB_OFFLINE=1           # everything comes from the prefetched cache
export TORCH_DISABLE_NATIVE_JIT=1 # the job image has no C compiler for Triton
export OUT="${OUT:-outputs/ts_smoke}"

exec uv run python src/smoke_ts.py
