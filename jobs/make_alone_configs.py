"""Write the configs and job scripts of the target-alone runs (src/measure_alone.py): the four Chronos-T5 sizes,
NH2's 50 datasets and targets (seed 2, up to 1,000 per dataset), 10 noisy neighbours at six noise strengths.

    uv run python jobs/make_alone_configs.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NH2 = json.loads((ROOT / "jobs" / "nh2_small_s5.json").read_text())
COMMON = dict(target_seeds=NH2["target_seeds"], n_targets=NH2["n_targets"], n_neighbours=10,
              alphas=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
PER_BATCH = {"mini": 128, "small": 128, "base": 64, "large": 32}     # x 61 sequences of 64 values
TIME = {"mini": "0:45", "small": "0:45", "base": "1:00", "large": "2:30"}
SH = """# Target alone (no context) on Chronos-T5-{size}: clean log-probs + Min-K%++ statistics + 10 noisy neighbours at six
# noise strengths (docs/next-plan.html). NH2's datasets and targets. Output: outputs/alone_{size}. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time {time} jobs/alone_{size}.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/alone_{size}.json uv run python src/measure_alone.py
"""


def main():
    for size, per in PER_BATCH.items():
        cfg = dict(out=f"outputs/alone_{size}", models=[f"amazon/chronos-t5-{size}"], **COMMON, targets_per_batch=per,
                   datasets=NH2["datasets"])
        (ROOT / "jobs" / f"alone_{size}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (ROOT / "jobs" / f"alone_{size}.sh").write_text(SH.format(size=size, time=TIME[size]))
    smoke = dict(out="outputs/alone_smoke", models=["amazon/chronos-t5-mini"], **{**COMMON, "n_targets": 6},
                 targets_per_batch=4, datasets=["m4_weekly", "ett1", "london_smart_meters"])
    (ROOT / "jobs" / "alone_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
    print("written alone_{mini,small,base,large}.json/.sh and alone_smoke.json")


if __name__ == "__main__":
    main()
