"""Configs for G1, planted series at known doses (src/plant_ts.py, docs/positioning.html), 2026-12-18.

Planted datasets: ten Chronos-T5 non-members with many series (the coin flip is per series). Background: eight
member datasets. Scoring: the NH2 set-up (seed 2, up to 1,000 targets, 5 same-dataset contexts, S5 scale) plus the
six one-value edits of ES1 and the planting check (oracle), on the base model and on the planted model.

    uv run python jobs/make_g1_configs.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANT = ["dominick", "loop_seattle", "pems08", "traffic", "bitbrains_fast_storage", "boom_hourly", "bitbrains_rnd",
         "tourism_monthly", "restaurant", "covid_deaths"]
BACKGROUND = ["m4_hourly", "electricity_hourly", "kdd_cup_2018", "uber_tlc_hourly", "wind_farms_hourly",
              "pedestrian_counts", "taxi_30min", "temperature_rain"]
EDITS = [dict(name=f"edit_{'m' if a < 0 else 'p'}{abs(a):g}", size=a) for a in [-2, -1, -0.5, 0.5, 1, 2]]


def plant(out, datasets, background, n):
    return dict(out=out, model="amazon/chronos-t5-small", datasets=datasets, background=background,
                doses=[0, 1, 4, 16, 64], n_targets=n, target_seed=2, group_seed=0, batch_size=64,
                learning_rate=1e-4, seed=0)


def score(out, planted_model, datasets, n, runs, edits):
    return dict(out=out, models=["amazon/chronos-t5-small", planted_model], target_seeds=[2], n_targets=n, runs=runs,
                batch_size=256, scale="independent", own=0, ctx_len=512, conditions=["same"], parts={},
                other_of=dict(zip(datasets, datasets[1:] + datasets[:1])), datasets=datasets, edits=edits, oracle=True)


def main():
    (HERE / "g1_plant.json").write_text(json.dumps(plant("outputs/g1_plant", PLANT, BACKGROUND, 1000), indent=2) + "\n")
    (HERE / "g1_score.json").write_text(json.dumps(score("outputs/g1_score", "outputs/g1_plant/checkpoints/final",
                                                         PLANT, 1000, 5, EDITS), indent=2) + "\n")
    small = ["restaurant", "covid_deaths"]
    (HERE / "g1_plant_smoke.json").write_text(json.dumps(dict(plant("outputs/g1_plant_smoke", small, ["m4_hourly"], 20), batch_size=8), indent=2) + "\n")
    (HERE / "g1_score_smoke.json").write_text(json.dumps(score("outputs/g1_score_smoke", "outputs/g1_plant_smoke/checkpoints/final",
                                                               small, 20, 2, EDITS[:2]), indent=2) + "\n")


if __name__ == "__main__":
    main()
