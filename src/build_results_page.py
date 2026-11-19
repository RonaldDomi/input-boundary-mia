"""Build results.html (project root; called datasets.html until 2026-11-18) from the NH2 runs on the four Chronos-T5
sizes (outputs/nh2_{size}_s5) and the target-alone runs (outputs/alone_{size}: the competitors).

Rebuilt 2026-11-16 on the latest results (the first version showed a 10-dataset Mac illustration, kept in git history
and in figures/9_dataset_circles/). Per target: Δ = mean log-prob of the target values with a same-dataset context −
without, averaged over its 5 contexts (first value left out); a target is
"hurt" if Δ < 0. Per dataset and model: the share of targets helped / hurt, the spread of Δ, and up to 120 targets' Δ
for the dots (and the same for the competitors of COMP_DOTS). Competitors per dataset and model (src/alone_analysis.py, mean over targets, first value left out): loss, Min-K%,
Min-K%++, zlib ratio, noisy neighbours at the six noise strengths. Dataset facts: outputs/nh2_analysis/datasets_meta.csv
(src/nh2_datasets_meta.py).

    uv run python src/build_results_page.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from alone_analysis import target_scores

ROOT = Path(__file__).resolve().parent.parent
SIZES = [("mini", "20M"), ("small", "46M"), ("base", "200M"), ("large", "710M")]
Q = [10, 25, 50, 75, 90]
DOTS = 120
COMP_DOTS = ["loss", "mink", "minkpp", "zlib", "nn_1"]     # competitors shown per target in tab 1
NAMES = {"m4_hourly": "M4 hourly", "m4_daily": "M4 daily", "m4_weekly": "M4 weekly", "m4_monthly": "M4 monthly",
         "m4_quarterly": "M4 quarterly", "m4_yearly": "M4 yearly", "kdd_cup_2018": "KDD Cup 2018", "nn5_daily": "NN5 (ATMs)",
         "fred_md": "FRED-MD", "covid_deaths": "COVID deaths", "loop_seattle": "LOOP Seattle", "sz_taxi": "SZ taxi",
         "ett1": "ETT1", "ett2": "ETT2", "ercot": "ERCOT", "saugeenday": "Saugeen river", "m5": "M5", "pems08": "PEMS08",
         "uber_tlc_hourly": "Uber hourly", "uber_tlc_daily": "Uber daily", "taxi_30min": "taxi 30 min", "taxi_1h": "taxi 1 h",
         "boom_hourly": "BOOM hourly", "bizitobs_service": "BizITObs service", "m_dense": "M-DENSE",
         "wiki_daily_100k": "Wikipedia daily", "wiki_pageviews_2026": "Wikipedia 2026", "era5_2026": "ERA5 2026",
         "nyc_taxi_2026": "NYC taxi 2026", "ecobici_2026": "Ecobici 2026", "ushcn_daily": "USHCN daily"}


def freq(step):
    s = pd.Timedelta(step).total_seconds()
    for limit, name in [(60, "secondly"), (299, "minutely"), (301, "5 min"), (901, "15 min"), (1801, "30 min"),
                        (3601, "hourly"), (86401, "daily"), (7 * 86401, "weekly"), (32 * 86400, "monthly"),
                        (93 * 86400, "quarterly")]:
        if s <= limit:
            return name
    return "yearly"


def deltas(path, skip):
    t = pq.read_table(path, columns=["target", "condition", "logprobs"]).to_pandas()
    t = t[t.condition.isin(["none", "same"])]
    t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[skip:])))
    none = t[t.condition == "none"].set_index("target").lp
    same = t[t.condition == "same"].groupby("target").lp.mean()
    return (same - none.reindex(same.index)).to_numpy()


def main():
    meta = pd.read_csv(ROOT / "outputs" / "nh2_analysis" / "datasets_meta.csv").set_index("dataset")
    rng = np.random.default_rng(0)
    rng_comp = np.random.default_rng(1)       # separate stream: CoDeC's dots stay as before
    data = []
    for name, m in meta.iterrows():
        d = dict(id=name, name=NAMES.get(name, name.replace("_", " ")), label=m.label, group=m.group, domain=m.domain,
                 note="" if pd.isna(m.note) else m.note, freq=freq(m.step), series=int(m.series),
                 datapoints=int(m.datapoints), models={})
        for size, _ in SIZES:
            path = ROOT / "outputs" / f"nh2_{size}_s5" / f"chronos-t5-{size}" / "seed2" / "logprobs" / f"{name}.parquet"
            r = {}
            for key, skip in [("skip1", 1)]:
                v = deltas(path, skip)
                r["n"] = len(v)
                r[f"helped_{key}"] = round(float((v > 0).mean()), 4)
                r[f"hurt_{key}"] = round(float((v < 0).mean()), 4)
                r[f"q_{key}"] = [round(float(x), 4) for x in np.percentile(v, Q)]
                pick = v if len(v) <= DOTS else rng.choice(v, DOTS, replace=False)
                r[f"dots_{key}"] = [round(float(x), 3) for x in pick]
            alone = ROOT / "outputs" / f"alone_{size}" / f"chronos-t5-{size}" / "seed2"
            for key, skip in [("skip1", 1)]:
                T = target_scores(alone / "logprobs" / f"{name}.parquet", alone / "neighbours" / f"{name}.parquet", skip)
                r[f"comp_{key}"] = {c: round(float(v), 5) for c, v in T.drop(columns="target").mean().items()}
            for c in COMP_DOTS:                     # per target, for tab 1: quantiles and up to 120 dots
                v = T[c].to_numpy()
                r[f"q_{c}"] = [round(float(x), 4) for x in np.percentile(v, Q)]
                pick = v if len(v) <= DOTS else rng_comp.choice(v, DOTS, replace=False)
                r[f"dots_{c}"] = [round(float(x), 4) for x in pick]
            d["models"][size] = r
        data.append(d)
        print(f"{name:24s} " + " ".join(f"{s}:{d['models'][s]['hurt_skip1']:.3f}" for s, _ in SIZES), flush=True)
    page = (Path(__file__).with_name("results_page_template.html").read_text()
            .replace("__DATA__", json.dumps(data)).replace("__SIZES__", json.dumps(SIZES)))
    (ROOT / "results.html").write_text(page)
    print("written results.html")


if __name__ == "__main__":
    main()
