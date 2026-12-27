"""Write the configs and job scripts of the ReCaLL / Con-ReCall prefix runs (src/measure_prefix.py): the four
Chronos-T5 sizes, NH2's 50 datasets and targets (seed 2, up to 1,000 per dataset), the prefixes of
jobs/recall_map.json (non-member and member side, 5 fixed sets, 1 piece of up to 512 values or 2 of up to 256).

    uv run python jobs/make_prefix_configs.py

Time limits: about 718,000 scored sequences per size. The target-alone runs scored 2.2 million sequences in 2 min
(mini) to 40 min (large); a sequence here also attends to a prefix of up to 512 values (an estimated 2-3 times the
work), so the limits below are about twice the expected time. The jobs are resumable.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NH2 = json.loads((ROOT / "jobs" / "nh2_small_s5.json").read_text())
COMMON = dict(target_seeds=NH2["target_seeds"], n_targets=NH2["n_targets"], map="jobs/recall_map.json", sets=5,
              shapes=["1x512", "2x256"])
PER_BATCH = {"mini": 256, "small": 256, "base": 128, "large": 64}    # targets per forward pass, one fixed prefix
TIME = {"mini": "0:30", "small": "0:30", "base": "1:00", "large": "2:00"}
SH = """# ReCaLL / Con-ReCall prefixes on Chronos-T5-{size}: every target with a fixed non-member and a fixed member prefix
# (jobs/recall_map.json, docs/recall-prefix-map.html), 5 sets x 2 shapes. NH2's datasets and targets.
# Output: outputs/prefix_{size}. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time {time} jobs/prefix_{size}.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/prefix_{size}.json uv run python src/measure_prefix.py
"""


def main():
    for size, per in PER_BATCH.items():
        cfg = dict(out=f"outputs/prefix_{size}", models=[f"amazon/chronos-t5-{size}"], **COMMON,
                   targets_per_batch=per, datasets=NH2["datasets"])
        (ROOT / "jobs" / f"prefix_{size}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (ROOT / "jobs" / f"prefix_{size}.sh").write_text(SH.format(size=size, time=TIME[size]))
    smoke = dict(out="outputs/prefix_smoke", models=["amazon/chronos-t5-mini"], **{**COMMON, "n_targets": 40},
                 targets_per_batch=64, datasets=["wiki_daily_100k", "wiki_pageviews_2026", "m4_monthly", "fred_md",
                                                 "solar_1h", "saugeenday", "electricity_hourly", "traffic"])
    (ROOT / "jobs" / "prefix_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
    print("written prefix_{mini,small,base,large}.json/.sh and prefix_smoke.json")


if __name__ == "__main__":
    main()
