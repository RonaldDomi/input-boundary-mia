#!/usr/bin/env bash
# Wave A Job 2: Clean Multi-Model Released Audit (Section 2 Confound + Section 6 Clean 2026 Twins)
# across ALL 7 released TSFMs (Chronos-T5-small/large, Bolt-base, C3-large, C2-synth, TimesFM-2.0, Moirai-1.1).
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:00 jobs/released_audit_v2.sh
set -euo pipefail
cd /home/coder/codec-ts
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export RELEASED_AUDIT_OUT=outputs/released_audit_v2

echo "=== Part 1: Main env (Chronos-T5, Bolt, C3, C2-synth, TimesFM-2.0) ==="
uv run python src/run_released_audit_v2.py

echo "=== Part 2: uni2ts env (Moirai-1.1-R-base) ==="
envs/uni2ts/.venv/bin/python src/run_released_audit_moirai.py
