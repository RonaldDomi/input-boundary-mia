#!/usr/bin/env bash
set -euo pipefail
cd /home/coder/codec-ts
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export SHIFT_KNOB_OUT=outputs/shift_knob
uv run python src/run_shift_knob.py
