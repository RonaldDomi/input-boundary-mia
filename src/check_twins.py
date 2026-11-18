"""Checks of the 2026 twins (src/fetch_data.py) against the seen dataset each one copies: are they the same kind of
data? Run locally after copying data/extra/<twin>.parquet from the workspace.

Per pair: series, length, share missing, share zeros, typical level (median over series of the mean |value|), and
the shape of the daily (sub-daily data) or weekly (daily data) profile: each series divided by its mean, averaged
per hour of the day (or day of the week) over all series; corr = correlation of the original's and the twin's
profile. Pieces = datapoints of measure_nohist (512-value pieces after the first 64 values, at least 100 values);
256+ = whole 256-value pieces in the series (prefix material; the first 64 values are not skipped). Wind farms:
the kinds of units by shape (unit_kinds). Figure: one week (or 10 weeks) of two series of each pair.

    uv run python src/check_twins.py   -> outputs/twins_check/report.txt, examples.png
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_nohist as M  # noqa: E402
from measure_prefix import unit_kind  # noqa: E402
from ts_data import ALL_DATASETS, EXTRA_DIR, _chronos_files, load  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "twins_check"
PAIRS = [("uber_tlc_hourly", "uber_tlc_hourly_2026"), ("uber_tlc_daily", "uber_tlc_daily_2026"),
         ("taxi_30min", "taxi_30min_2026"), ("taxi_1h", "nyc_taxi_2026"),
         ("pedestrian_counts", "pedestrian_counts_2026"), ("mexico_city_bikes", "ecobici_2026"),
         ("kdd_cup_2018", "kdd_cup_london_2026"), ("wind_farms_hourly", "wind_farms_hourly_2026"),
         ("ushcn_daily", "ushcn_daily_2026"), ("temperature_rain", "temperature_rain_2026"),
         ("wiki_daily_100k", "wiki_pageviews_2026")]
NO_PROFILE = {"ushcn_daily", "temperature_rain"}   # temperature: no daily or weekly cycle to compare


def original(name):
    """Series (float32, as the runs read them) and their start times; kdd_cup_2018: the London part only."""
    c = ALL_DATASETS[name]
    series, step = load(name)
    if c["source"] == "local":
        starts = pd.read_parquet(EXTRA_DIR / f"{name}.parquet", columns=["start"])["start"].tolist()
    else:
        t = pq.read_table(_chronos_files(c["path"])[0].parent, columns=["timestamp"])["timestamp"]
        starts = pd.to_datetime(pc.list_element(t, 0).to_pandas()).tolist()
    if name == "kdd_cup_2018":
        city = pq.read_table(_chronos_files(c["path"])[0].parent, columns=["city"])["city"].to_pylist()
        keep = [i for i, x in enumerate(city) if x == "London"]
        series, starts = [series[i] for i in keep], [starts[i] for i in keep]
    return series, starts, step


def twin(name):
    df = pd.read_parquet(EXTRA_DIR / f"{name}.parquet")
    series, step = load(name)
    return series, df["start"].tolist(), step


def profile(series, starts, step):
    """Mean per hour of the day (sub-daily) or day of the week (daily) of each series / its mean; mean over series."""
    daily = step >= pd.Timedelta(days=1)
    rows = []
    for y, t0 in zip(series, starts):
        y = np.asarray(y, dtype=float)
        m = np.nanmean(np.abs(y)) if np.isfinite(y).any() else 0
        if m <= 0:
            continue
        t = pd.DatetimeIndex(pd.Timestamp(t0) + step * np.arange(len(y)))
        key = t.dayofweek if daily else t.hour * 60 + t.minute
        rows.append(pd.Series(y / m).groupby(np.asarray(key)).mean())
    return pd.concat(rows, axis=1).mean(axis=1)


def stats(series, step):
    v = [np.asarray(y, dtype=float) for y in series]
    allv = np.concatenate(v)
    dps = M.datapoints(series)
    return dict(series=len(v), length=int(np.median([len(y) for y in v])), step=str(step),
                missing=float(np.isnan(allv).mean()), zeros=float(np.nanmean(allv == 0)),
                level=float(np.median([np.nanmean(np.abs(y)) for y in v if np.isfinite(y).any()])),
                pieces=len(dps), pieces256=sum(len(y) // 256 for y in v))


def unit_kinds(series, starts, step):
    """Shares of AEMO units by shape (measure_prefix.unit_kind)."""
    kinds = [unit_kind(y, pd.DatetimeIndex(pd.Timestamp(t0) + step * np.arange(len(y))).hour.to_numpy())
             for y, t0 in zip(series, starts)]
    c = pd.Series(kinds).value_counts(normalize=True)
    return ", ".join(f"{k} {c.get(k, 0):.0%}" for k in ["wind-like", "solar-like", "baseload-like", "mostly zero",
                                                         "empty"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep, figs = [], []
    head = (f"{'pair':48s} {'series':>7s} {'length':>7s} {'step':>9s} {'missing':>8s} {'zeros':>6s} {'level':>9s} "
            f"{'pieces':>7s} {'256+':>6s}")
    rep += ["Seen dataset (first line) vs its 2026 twin (second line); profile corr = shape of the daily or weekly "
            "cycle; pieces = target pieces (as the runs); 256+ = whole 256-value pieces (prefix material)", "", head]
    for orig, tw in PAIRS:
        So, to, step_o = original(orig)
        St, tt, step_t = twin(tw)
        for label, S, step in [(orig, So, step_o), (f"  {tw}", St, step_t)]:
            s = stats(S, step)
            rep.append(f"{label:48s} {s['series']:7d} {s['length']:7d} {s['step']:>9s} {s['missing']:8.1%} "
                       f"{s['zeros']:6.1%} {s['level']:9.2f} {s['pieces']:7d} {s['pieces256']:6d}")
        if orig not in NO_PROFILE:
            po, pt = profile(So, to, step_o), profile(St, tt, step_t)
            common = po.index.intersection(pt.index)
            r = np.corrcoef(po[common], pt[common])[0, 1]
            unit = "day of the week" if step_o >= pd.Timedelta(days=1) else "time of day"
            rep.append(f"  profile corr ({unit}, {len(common)} points): {r:.2f}")
        if orig == "wind_farms_hourly":
            for label, S, st, step in [(orig, So, to, step_o), (tw, St, tt, step_t)]:
                rep.append(f"  {label} units: {unit_kinds(S, st, step)}")
        figs.append((orig, tw, So, to, step_o, St, tt, step_t))
        print(f"{orig} done", flush=True)
    (OUT / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))

    fig, axes = plt.subplots(len(figs), 2, figsize=(13, 2.1 * len(figs)))
    rng = np.random.default_rng(0)
    for row, (orig, tw, So, to, so, St, tt, st) in zip(axes, figs):
        for ax, name, S, starts, step in [(row[0], orig, So, to, so), (row[1], tw, St, tt, st)]:
            n = min(len(S), 2)
            week = int(pd.Timedelta(days=7 if step < pd.Timedelta(days=1) else 70) / step)
            for i in rng.choice(len(S), n, replace=False):
                y = np.asarray(S[i], dtype=float)
                a = int(rng.integers(0, max(1, len(y) - week)))
                seg = y[a: a + week]
                ax.plot(seg / (np.nanmean(np.abs(seg)) or 1), lw=0.8)
            ax.set_title(f"{name} ({'one week' if step < pd.Timedelta(days=1) else '10 weeks'}, two series, "
                         f"each / its mean)", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=110)
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
