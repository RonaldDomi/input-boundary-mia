"""Configs for the Chronos-3 study (docs/c3-plan.md) and the G1/G2 seed replicates, 2026-12-18.

    uv run python jobs/make_c3_configs.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = lambda name, c: (HERE / name).write_text(json.dumps(c, indent=2) + "\n")
C3 = [("c3-large", "amazon/chronos-3-large"), ("c3-base", "amazon/chronos-3-base"), ("c3-small", "amazon/chronos-3-small"),
      ("c3-mini", "amazon/chronos-3-mini"), ("c3-tiny", "amazon/chronos-3-tiny")]
REF = [("c2-synth", "autogluon/chronos-2-synth", "c2"), ("bolt-base", "amazon/chronos-bolt-base", "bolt"),
       ("c2", "autogluon/chronos-2", "c2"), ("c2-small", "autogluon/chronos-2-small", "c2")]


def main():
    models = ([dict(tag=t, name=n, kind="c3") for t, n in C3[:1]] + [dict(tag=t, name=n, kind=k) for t, n, k in REF[:2]]
              + [dict(tag=t, name=n, kind="c3") for t, n in C3[1:]] + [dict(tag=t, name=n, kind=k) for t, n, k in REF[2:]])
    W("c3_released.json", dict(out="outputs/c3_released", batch_size=256, tier2_models=["c3-large", "c3-mini", "c2-synth"],
                               tier2_cap=6000, models=models,
                               windows=[f"outputs/c3_windows/{c}.parquet" for c in ["quito", "boom", "twins", "gift", "h4"]]))
    W("c3_plant.json", dict(out="outputs/c3_plant", model="amazon/chronos-3-mini",
                            datasets=["bitbrains_fast_storage", "bitbrains_rnd", "loop_seattle", "sz_taxi", "m_dense",
                                      "bizitobs_service", "ercot", "m5", "nn5_daily"],
                            background=["m4_hourly", "electricity_hourly", "kdd_cup_2018", "taxi_30min", "wind_farms_hourly",
                                        "pedestrian_counts", "london_smart_meters", "temperature_rain"],
                            doses=[0, 1, 4, 16, 64], n_windows=1000, group_seed=0, batch_size=64, learning_rate=1e-4, seed=0))
    W("c3_plant_score.json", dict(out="outputs/c3_plant_score", batch_size=256, tier2_models=["c3-mini-base", "c3-mini-planted"],
                                  tier2_cap=6000, windows=["outputs/c3_plant/windows.parquet"],
                                  models=[dict(tag="c3-mini-base", name="amazon/chronos-3-mini", kind="c3"),
                                          dict(tag="c3-mini-planted", name="outputs/c3_plant/checkpoints/final", kind="c3")]))
    g1p, g1s = json.loads((HERE / "g1_plant.json").read_text()), json.loads((HERE / "g1_score.json").read_text())
    g2p, g2s = json.loads((HERE / "g2_plant.json").read_text()), json.loads((HERE / "g2_score_planted.json").read_text())
    for k in [1, 2]:
        W(f"g1_plant_s{k}.json", dict(g1p, out=f"outputs/g1_plant_s{k}", group_seed=k, seed=k))
        W(f"g1_score_s{k}.json", dict(g1s, out=f"outputs/g1_score_s{k}",
                                      models=["amazon/chronos-t5-small", f"outputs/g1_plant_s{k}/checkpoints/final"]))
        W(f"g2_plant_s{k}.json", dict(g2p, out=f"outputs/g2_plant_s{k}", group_seed=k, seed=k))
        W(f"g2_score_planted_s{k}.json", dict(g2s, out=f"outputs/g2_score_s{k}/planted",
                                              model=f"outputs/g2_plant_s{k}/checkpoints/final"))


if __name__ == "__main__":
    main()
