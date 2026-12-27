"""Build docs/nh2-results.html: a plain-language recap of the two NH2 jobs (main run 1090, E4 run 1091).

Numbers come from outputs/nh2_analysis/dataset_scores.csv and report_main.txt (written by src/nh2_analysis.py) and,
for E4, from the raw E4 outputs via nh2_analysis.scores.

    uv run python src/build_nh2_report.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nh2_analysis as A  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"m4_daily": "M4 daily", "m4_weekly": "M4 weekly", "m4_monthly": "M4 monthly", "m4_hourly": "M4 hourly",
         "m4_quarterly": "M4 quarterly", "m4_yearly": "M4 yearly", "nn5_daily": "NN5 (ATMs)", "kdd_cup_2018": "KDD Cup 2018",
         "exchange_rate": "exchange rate", "saugeenday": "Saugeen river", "rideshare": "rideshare",
         "wiki_pageviews_2026": "Wikipedia 2026", "wiki_daily_100k": "Wikipedia (seen)", "nyc_taxi_2026": "NYC taxi 2026",
         "taxi_1h": "taxi 1h (seen)", "ecobici_2026": "Ecobici 2026", "mexico_city_bikes": "Mexico City bikes (seen)",
         "era5_2026": "ERA5 2026", "weather": "weather"}


def main():
    D = pd.read_csv(ROOT / "outputs" / "nh2_analysis" / "dataset_scores.csv")
    main_rows = [dict(name=NAMES.get(r.dataset, r.dataset.replace("_", " ")), id=r.dataset, label=r.label, n=int(r.n),
                      share=round(float(r.share), 4), matched=round(float(r.share_matched), 4))
                 for r in D.itertuples()]
    run_dir, tags = ROOT / "outputs" / "nh2_e4_s5", {"base": "chronos-t5-small", "A": "group_a_step-16000",
                                                     "B": "group_b_step-16000"}
    sc = {k: A.scores(run_dir, t, 1)[0].set_index("dataset") for k, t in tags.items()}
    e4_rows = [dict(name=NAMES.get(d, d.replace("_", " ")), group=g, **{k: round(float(sc[k].loc[d, "share"]), 4) for k in tags})
               for g, ds in [("A", A.GROUP_A), ("B", A.GROUP_B)] for d in ds]
    html = (Path(__file__).with_name("nh2_report_template.html").read_text()
            .replace("__MAIN__", json.dumps(main_rows)).replace("__E4__", json.dumps(e4_rows)))
    (ROOT / "docs" / "nh2-results.html").write_text(html)
    print("written docs/nh2-results.html")


if __name__ == "__main__":
    main()
