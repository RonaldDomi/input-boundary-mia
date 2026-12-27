#!/usr/bin/env bash
# Fix Job 2 (~25m GPU): Fixed Counterfactual Layer Comb + Health-Gated LoRA (Bug #7) + Claim #5 Align-Then-Attack Check.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:00 jobs/fix_mech_and_align.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export MECH_SEC_OUT=outputs/mech_and_security
export ONLY_LAYER_LORA=1
export ALIGN_ATTACK_OUT=outputs/align_then_attack

echo "=== 1/2: Counterfactual Layer Comb (zero alignment confound) + Health-Gated LoRA/Stem (lr=5e-5) ==="
uv run python src/run_mech_and_security.py

echo "=== 2/2: Two-Stage Held-Out 'Phase-Align, Then Attack' Protocol Validation (Chronos-3 & TimesFM-2.0) ==="
uv run python src/run_align_then_attack.py
