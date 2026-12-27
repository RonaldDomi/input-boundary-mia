# Fail-fast smoke test for ALL 4 new ICML runners (TSFM: T5/Bolt/C3/TimesFM, Text: Pythia-160M, Moirai-1.1, Released).
# Runs tiny 25-series slices in ~2-3 min on 1 GPU to verify zero shape/API/offline bugs before launching full waves.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:15 jobs/framing_suite_smoke.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p outputs/framing_suite_smoke
python3 - <<'EOF'
import json
from pathlib import Path
base = Path("outputs/framing_suite_smoke")
(base / "t5.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/t5", tag="t5", kind="t5", model="amazon/chronos-t5-small", seeds=[0], arms=["scale_jitter", "crop", "tsmixup"], max_per_dataset=25, batch_size=32, learning_rate=1e-4, cooldown_steps=2, score_batch=64)))
(base / "bolt.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/bolt", tag="bolt", kind="bolt", model="amazon/chronos-bolt-small", seeds=[0], arms=["exact"], max_per_dataset=25, batch_size=32, learning_rate=1e-4, cooldown_steps=2, score_batch=64)))
(base / "c3.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/c3", tag="c3", kind="c3", model="amazon/chronos-3-small", seeds=[0], arms=["patch_aligned_crop", "dilution_5pct"], max_per_dataset=25, batch_size=32, learning_rate=1e-4, cooldown_steps=2, score_batch=64)))
(base / "tfm.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/tfm", tag="tfm", kind="timesfm", model="google/timesfm-2.0-500m-pytorch", seeds=[0], arms=["exact"], max_per_dataset=25, batch_size=32, learning_rate=2e-5, cooldown_steps=2, score_batch=64)))
(base / "text.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/text", tag="pythia160m", model="EleutherAI/pythia-160m", seeds=[0], learning_rate=2e-5, n_per_ds=30, max_bg_chunks=2000, batch_size=32, cooldown_steps=2)))
(base / "moirai.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/moirai", tag="moirai", model="Salesforce/moirai-1.1-R-base", seeds=[0], max_per_dataset=25, batch_size=32, learning_rate=5e-5, cooldown_steps=2, score_batch=64)))
(base / "rel.json").write_text(json.dumps(dict(out="outputs/framing_suite_smoke/rel", max_series=10, models=[
    dict(tag="t5s", kind="t5", name="amazon/chronos-t5-small"),
    dict(tag="c3l", kind="c3", name="amazon/chronos-3-large"),
    dict(tag="bolt", kind="bolt", name="amazon/chronos-bolt-base"),
    dict(tag="c2s", kind="c2", name="autogluon/chronos-2-synth"),
    dict(tag="tfm", kind="timesfm", name="google/timesfm-2.0-500m-pytorch"),
])))
EOF
CONFIG=outputs/framing_suite_smoke/t5.json uv run python src/run_framing_tsfm.py
CONFIG=outputs/framing_suite_smoke/bolt.json uv run python src/run_framing_tsfm.py
CONFIG=outputs/framing_suite_smoke/c3.json uv run python src/run_framing_tsfm.py
CONFIG=outputs/framing_suite_smoke/tfm.json uv run python src/run_framing_tsfm.py
CONFIG=outputs/framing_suite_smoke/text.json uv run python src/run_framing_text.py
CONFIG=outputs/framing_suite_smoke/moirai.json envs/uni2ts/.venv/bin/python src/run_framing_moirai.py
CONFIG=outputs/framing_suite_smoke/rel.json uv run python src/run_framing_released.py
echo "ALL SMOKE CHECKS PASSED!"
