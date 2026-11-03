# TW3 (docs/inference-validation-plan.md, T4 and Figure 3): Moirai 1.1-R and 1.0-R (small, base, large; trained on
# LOTSA) on the 34 datasets, same targets and conditions as TA4 (quantiles 0.1-0.9 from 200 samples, seed 0; exact
# log-likelihood stored as secondary). Runs in its own environment (envs/uni2ts; uni2ts with torch 2.14).
# Output: outputs/tw3_moirai_v2 (v1 = cancelled job 580, too slow; its partial files are not used). Est. 2-4 h.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 8:00 jobs/tw3_moirai.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw3_moirai.json uv run --project envs/uni2ts --frozen python src/measure_q.py
