"""Write the IR1 job configs (docs/checks-plan.md, instance recovery, counterparts row 19): jobs/ir1_smoke.json and
jobs/ir1_small.json. Datasets: the 50 of NH2 (20 members, 23 non-members, 3 cousins, 4 twins) and the 12 of NH3 step 2.

    uv run python jobs/make_ir1_configs.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NH2 = [r["dataset"] for r in csv.DictReader((ROOT / "outputs" / "nh2_analysis" / "datasets_meta.csv").open())]
TWELVE = json.loads((ROOT / "jobs" / "nh3_twelve_s5.json").read_text())["datasets"]
COMMON = dict(models=["amazon/chronos-t5-small"], target_seeds=[2], n_targets=300, contexts=[256, 128, 64],
              num_samples=20, distractors=10, quantiles=[0.5, 0.1, 0.9], batch_size=32)


def main():
    small = dict(out="outputs/ir1_small", **COMMON, datasets=NH2 + TWELVE)
    smoke = dict(small, out="outputs/ir1_smoke", n_targets=4, contexts=[256, 128], num_samples=4,
                 datasets=["m4_weekly", "ett1", "uber_tlc_hourly_2026"])
    for name, cfg in [("ir1_small", small), ("ir1_smoke", smoke)]:
        (ROOT / "jobs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(name, len(cfg["datasets"]), "datasets")


if __name__ == "__main__":
    main()
