# PM1 (docs/prefix-mia-plan.md): Chronos-2, -Synth, TimesFM-2.5, Toto-2.0-2.5B base, TimesFM-2.0 on 48 datasets
# + their IAAFT surrogates; share score, fixed non-member (USGS), member (London) and synthetic prefixes. Est. 1-3 h.
# Output: outputs/pm1_main. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 8:00 jobs/pm1_main.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/pm1_main.json uv run python src/measure_q.py
