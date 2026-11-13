"""Write the NH2 job configs (docs/nohist-plan.md, NH2): jobs/nh2_small_s5.json and jobs/nh2_e4_s5.json.

The "other" context comes from a fixed partner dataset, drawn once with a fixed seed among datasets of a different
source family (NH1 used the next dataset in the list, which paired relatives such as m4_daily -> m4_weekly).

    uv run python jobs/make_nh2_configs.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pm1_analysis import SOURCE  # noqa: E402

FAMILY = {**SOURCE, "ett1": "ett", "ett2": "ett", "temperature_rain": "aus_weather", "weather": "aus_weather"}
NH1 = json.loads((ROOT / "jobs" / "nh1_small_s5.json").read_text())["datasets"]
ADDED = ["electricity_15min", "ushcn_daily", "london_smart_meters", "wiki_daily_100k", "favorita_sales", "pems08",
         "boom_hourly"]
TWINS = ["wiki_pageviews_2026", "era5_2026", "nyc_taxi_2026", "ecobici_2026"]   # seen sources, 2026 data: descriptive
PARTS = {"m4_daily": "category", "m4_weekly": "category", "m4_monthly": "category", "m4_quarterly": "category",
         "m4_yearly": "category", "kdd_cup_2018": "measurement", "weather": "subset", "m5": "cat_id",
         "rideshare": "provider_name"}
E4 = json.loads((ROOT / "jobs" / "nh1_e4_s1.json").read_text())
COMMON = dict(target_seeds=[2], n_targets=1000, runs=5, batch_size=256, scale="independent", own=0, ctx_len=512,
              conditions=["same", "same_part", "other", "noise", "shuffled"], min_part_contexts=5)


def partners(datasets, seed):
    """A fixed partner per dataset, from another source family (random, seeded; repeated until valid)."""
    fam = lambda d: FAMILY.get(d, d)
    rng = np.random.default_rng(seed)
    for _ in range(10_000):
        perm = list(rng.permutation(datasets))
        pairs = dict(zip(datasets, perm))
        if all(fam(a) != fam(b) for a, b in pairs.items()):
            return pairs
    raise RuntimeError("no valid partner assignment")


def main():
    main_ds = NH1 + ADDED + TWINS
    main = dict(out="outputs/nh2_small_s5", models=["amazon/chronos-t5-small"], **COMMON, datasets=main_ds,
                parts={d: c for d, c in PARTS.items() if d in main_ds}, other_of=partners(main_ds, 2026_11_12))
    e4_ds = E4["datasets"]
    e4 = dict(out="outputs/nh2_e4_s5", models=E4["models"], **COMMON, datasets=e4_ds,
              parts={d: c for d, c in PARTS.items() if d in e4_ds}, other_of=partners(e4_ds, 2026_11_12))
    # other Chronos-T5 sizes (2026-11-12): CoDeC's setup only, same datasets, targets and partners as the small run;
    # the sanity contexts (noise, shuffled) were checked once on T5-small and are dropped
    sizes = {f"nh2_{size}_s5": dict(main, out=f"outputs/nh2_{size}_s5", models=[f"amazon/chronos-t5-{size}"],
                                    conditions=["same", "same_part", "other"], batch_size=128 if size == "large" else 256)
             for size in ["mini", "base", "large"]}
    # E4 dose-response (2026-11-13): the intermediate E4 checkpoints, scored exactly like the 16,000-step test
    doses = dict(e4, out="outputs/nh2_e4_doses_s5", conditions=["same", "same_part", "other"],
                 models=[f"outputs/ts_e4/group_{g}/checkpoints/step-{n}" for g in "ab" for n in (250, 1000, 4000)])
    sizes["nh2_e4_doses_s5"] = doses
    for name, cfg in [("nh2_small_s5", main), ("nh2_e4_s5", e4), *sizes.items()]:
        (ROOT / "jobs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(name, len(cfg["datasets"]), "datasets, parts:", list(cfg["parts"]))


if __name__ == "__main__":
    main()
