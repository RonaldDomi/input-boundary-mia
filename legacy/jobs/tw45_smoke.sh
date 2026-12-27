# Smoke for TW4/TW5 on the GPU (TiRex-2's GPU path is untested): Toto-2.0-2.5B and TiRex-2-gifteval-zs, 2 datasets, 4 targets. ~10 min.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 0:40 jobs/tw45_smoke.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
CONFIG=jobs/tw45_smoke.json uv run python src/measure_q.py
