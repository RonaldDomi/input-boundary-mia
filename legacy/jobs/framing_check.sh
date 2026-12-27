# Framing-lock diagnostic check (2026-12-21): T5 ultra-fine scale resonance + reference-free scale/trim attacks,
# Chronos-3 split-shift / left-trim framing probes, and clean dose-0-only CoDeC on existing G1 & C3 P1 checkpoints.
# Est. 4-6 min on 1 RTX PRO 6000. Output: outputs/framing_check/. Resumable per probe.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:25 jobs/framing_check.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/framing_check.json uv run python src/measure_framing_check.py
uv run python src/framing_check_analysis.py outputs/framing_check
