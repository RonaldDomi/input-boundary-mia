"""Write the NH3 job configs (docs/checks-plan.md, step 2): jobs/nh3_twelve_s5.json and jobs/nh3_twelve_smoke.json.

NH3 step 2 scores, with the NH2 set-up (Chronos-T5-small, S5, no own history, up to 1,000 targets per dataset,
one other datapoint in front x 5 draws), the twelve datasets that were fetched after NH2 and never scored: the eight
2026 twins of member sources and four new-source sets. Eleven are non-members matched in frequency and domain to
members; their purpose is the blind baseline and the strict end (counterparts rows 2 and 3).

The "other" context comes from a fixed partner among the twelve, from another source family (a twin belongs to its
source's family), drawn once with a fixed seed as in make_nh2_configs.py.

    uv run python jobs/make_nh3_configs.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pm1_analysis import SOURCE  # noqa: E402
from ts_data import ALL_DATASETS, TWIN_CATALOGUE  # noqa: E402

TWELVE = list(TWIN_CATALOGUE) + ["quitobench_hourly", "sg_carpark", "energinet_2026", "usgs_discharge_2026"]
NH2 = json.loads((ROOT / "jobs" / "nh2_small_s5.json").read_text())
COMMON = {k: NH2[k] for k in ["target_seeds", "n_targets", "runs", "batch_size", "scale", "own", "ctx_len",
                               "conditions", "min_part_contexts"]}


def family(d):
    src = ALL_DATASETS[d].get("twin_of", d)
    return SOURCE.get(src, src)


def partners(datasets, seed):
    """A fixed partner per dataset, from another source family (random, seeded; repeated until valid)."""
    rng = np.random.default_rng(seed)
    for _ in range(10_000):
        pairs = dict(zip(datasets, rng.permutation(datasets)))
        if all(family(a) != family(b) for a, b in pairs.items()):
            return {a: str(b) for a, b in pairs.items()}
    raise RuntimeError("no valid partner assignment")


def main():
    assert all(d in ALL_DATASETS for d in TWELVE), [d for d in TWELVE if d not in ALL_DATASETS]
    # none of the twelve has a part column, so the same_part condition is dropped (it needs a parts map)
    common = dict(COMMON, conditions=[c for c in COMMON["conditions"] if c != "same_part"])
    main_cfg = dict(out="outputs/nh3_twelve_s5", models=["amazon/chronos-t5-small"], **common, datasets=TWELVE,
                    parts={}, other_of=partners(TWELVE, 2026_12_16))
    smoke = dict(main_cfg, out="outputs/nh3_twelve_smoke", n_targets=4, datasets=TWELVE[:2] + TWELVE[-2:],
                 conditions=["same", "other"])
    smoke["other_of"] = {d: main_cfg["other_of"][d] for d in smoke["datasets"]}
    for name, cfg in [("nh3_twelve_s5", main_cfg), ("nh3_twelve_smoke", smoke)]:
        (ROOT / "jobs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(name, len(cfg["datasets"]), "datasets; partners:", cfg["other_of"])


if __name__ == "__main__":
    main()
