#!/usr/bin/env bash
# Wave A Job 1: Poster-grade visual probes (0->192 comb, 2D Scale x Shift heatmap + FrameToken ablation,
# Fig. 1B real forecast filmstrip, per-series histogram & log-log ROC parquets) across ALL 6 models.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:15 jobs/visual_probes.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; [ -f "$ROOT/pyproject.toml" ] && cd "$ROOT"
export TORCH_DISABLE_NATIVE_JIT=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export VISUAL_PROBES_OUT=outputs/visual_probes

echo "=== Part 1: Main env (Chronos-T5, Chronos-3, TimesFM-2.0, Chronos-Bolt, Pythia-160M) ==="
uv run python src/run_visual_probes.py

echo "=== Part 2: uni2ts env (Moirai-1.1-R-base) ==="
MOIRAI_LR=1e-5 envs/uni2ts/.venv/bin/python src/run_visual_probes_moirai.py
