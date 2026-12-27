# Fig. 3 / Table 1, second model: plain CoDeC (1 example in front, 5 runs) and the
# no-context pass for Pythia-410M on the 9 ablation datasets, 1000 targets each, float32.
# Same targets and contexts as the Fig. 9 job (same seeds), whose 1-example rows are
# the Pythia-1.4B column. Writes outputs/fig3/pythia-410m/. Takes ~10-15 minutes
# (~24M tokens). Resumable, like the Fig. 9 job.
#
# Needs Pythia-410M in the workspace cache (ws uv run python src/prefetch.py). Submit from the repo root:
#   wrun submit --gpus 1 --cpus 4 --mem 32 --time 1:00 jobs/fig3.sh
set -eu

export HF_HUB_OFFLINE=1             # everything comes from the prefetched cache; fail instead of downloading
export TORCH_DISABLE_NATIVE_JIT=1   # torch 2.14 compiles some ops with Triton, which needs a C compiler;
                                    # the job image has none: use the standard CUDA kernels instead
export CONFIG="${CONFIG:-jobs/fig3.json}"

exec uv run python src/measure_fig9.py
