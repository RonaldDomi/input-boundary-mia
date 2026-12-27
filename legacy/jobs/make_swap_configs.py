"""Write the configs and job scripts of the prefix-swap runs (src/measure_prefix.py, "prefixes" mode; 2026-11-18):
does a prefix's MEMBERSHIP matter once its source is held fixed? Every target of NH2's 50 datasets (seed 2, up to
1,000 per dataset) gets the same 10 prefixes: five foreign sources ("families"), each as a member prefix (the
source's trained data) and a non-member prefix (the same source in 2026). Later (docs/next-plan.html): for wiki and
ushcn also a non-member prefix from the same period as the member one (fetch_data.py: wiki_other_2018,
ushcn_other_old), to tell membership from period.

Matching: wiki pieces only from articles with a median of 100-2,000 views a day (the band of wiki_pageviews_2026);
wiki and ushcn member pieces only from their final 1,826 days ("last": 2018-2022, about 2010-2014, the years of the
planned same-period non-members); every piece has at most 20% zeros. 5 fixed sets, 2 pieces of up to 256 values.
Analysis (planned): per family, d = LL(M prefix) - LL(NM prefix) per target; AUC(seen > unseen) of the dataset
means of d, leaving out the family's own datasets (they are its positive control).

    uv run python jobs/make_swap_configs.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NH2 = json.loads((ROOT / "jobs" / "nh2_small_s5.json").read_text())
Z = {"max_zero": 0.2}
WIKI = {"median_band": [100, 2000], **Z}
PREFIXES = [
    {"name": "wiki:M", "family": "wiki", "kind": "M", "source": "wiki_daily_100k", "last": 1826, **WIKI},
    {"name": "wiki:NM2026", "family": "wiki", "kind": "NM2026", "source": "wiki_pageviews_2026", **WIKI},
    {"name": "ushcn:M", "family": "ushcn", "kind": "M", "source": "ushcn_daily", "last": 1826, **Z},
    {"name": "ushcn:NM2026", "family": "ushcn", "kind": "NM2026", "source": "ushcn_daily_2026", **Z},
    {"name": "uber:M", "family": "uber", "kind": "M", "source": "uber_tlc_hourly", **Z},
    {"name": "uber:NM2026", "family": "uber", "kind": "NM2026", "source": "uber_tlc_hourly_2026", **Z},
    {"name": "ped:M", "family": "ped", "kind": "M", "source": "pedestrian_counts", **Z},
    {"name": "ped:NM2026", "family": "ped", "kind": "NM2026", "source": "pedestrian_counts_2026", **Z},
    {"name": "aemo:M", "family": "aemo", "kind": "M", "source": "wind_farms_hourly", **Z},
    {"name": "aemo:NM2026", "family": "aemo", "kind": "NM2026", "source": "wind_farms_hourly_2026", **Z}]
COMMON = dict(target_seeds=NH2["target_seeds"], n_targets=NH2["n_targets"], sets=5, shapes=["2x256"], prefixes=PREFIXES)
PER_BATCH = {"mini": 256, "small": 256, "base": 128, "large": 64}
TIME = {"mini": "0:45", "small": "0:45", "base": "1:30", "large": "3:00"}   # ~1.8 M sequences, ~2.5x the map runs
SH = """# Prefix swap on Chronos-T5-{size}: every target with 10 fixed prefixes, five foreign sources each as member and
# non-member data (jobs/make_swap_configs.py). NH2's datasets and targets. Output: outputs/swap_{size}. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time {time} jobs/swap_{size}.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/swap_{size}.json uv run python src/measure_prefix.py
"""


def main():
    for size, per in PER_BATCH.items():
        cfg = dict(out=f"outputs/swap_{size}", models=[f"amazon/chronos-t5-{size}"], **COMMON, targets_per_batch=per,
                   datasets=NH2["datasets"])
        (ROOT / "jobs" / f"swap_{size}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (ROOT / "jobs" / f"swap_{size}.sh").write_text(SH.format(size=size, time=TIME[size]))
    smoke = dict(out="outputs/swap_smoke", models=["amazon/chronos-t5-mini"], **{**COMMON, "n_targets": 30}, targets_per_batch=64,
                 datasets=["wiki_daily_100k", "uber_tlc_hourly", "traffic", "m4_monthly", "saugeenday"])
    (ROOT / "jobs" / "swap_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
    print("written swap_{mini,small,base,large}.json/.sh and swap_smoke.json")


if __name__ == "__main__":
    main()
