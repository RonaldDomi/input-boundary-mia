"""Time-series datasets for CoDeC-TS on Chronos-T5, and the choice of targets.

Labels follow the Chronos paper (arXiv 2403.07815, Table 3):
  seen    in Chronos's training data (pretraining-only, or in-domain = trained except the last H values)
  unseen  never trained on, no close relative among the seen datasets
  cousin  never trained on, but the same source or collection as a seen dataset (reported separately)
Sources: the Chronos datasets (autogluon/chronos_datasets, Parquet) and GIFT-Eval (Salesforce/GiftEval, Arrow).
See notebooks/datasets.ipynb for the exploration behind the list, docs/codec-t5-defaults.md for the rules.

    series, step = load("m4_hourly")
    targets = select_targets("m4_hourly", series, n=100)
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from huggingface_hub import hf_hub_download, snapshot_download

OWN = 128           # own history in front of the future (docs/codec-t5-defaults.md)
MAX_FUTURE = 64     # Chronos-T5's prediction length; never more
MIN_FUTURE = 16     # shorter futures are too noisy to score
FIRST_FUTURE = 64   # the future starts at index >= 64: earlier values were never a training target
MIN_TARGETS = 100   # a dataset enters the main result with at least this many targets


def _chronos(path, label, group, H, domain, column="target", sparse=False, note=""):
    return dict(source="chronos", path=path, column=column, label=label, group=group, H=H,
                domain=domain, sparse=sparse, note=note)


def _gift(path, label, domain, sparse=False, note=""):
    return dict(source="gift", path=path, column="target", label=label, group="GIFT-Eval",
                H=0, domain=domain, sparse=sparse, note=note)


# sparse = at least 30% zeros (datasets.ipynb); kept, but flagged.
# Multivariate sources use one variable (column, or the first variable of GIFT-Eval rows).
# Left out: fewer than 100 series (pedestrian_counts, m_dense, jena_weather, bizitobs, saugeenday,
# us_births, ercot, ett, exchange_rate, australian_electricity, cif_2016) or too short
# (car_parts, hospital, quarterly/yearly M1, M3, tourism, nn5_weekly; m1_monthly: 48 targets with OWN = 128).
CATALOGUE = {
    # seen
    "m4_hourly":          _chronos("m4_hourly", "seen", "in-domain", 48, "various"),
    "m4_daily":           _chronos("m4_daily", "seen", "in-domain", 14, "various"),
    "m4_weekly":          _chronos("m4_weekly", "seen", "in-domain", 13, "various"),
    "m4_monthly":         _chronos("m4_monthly", "seen", "in-domain", 18, "various"),
    "electricity_hourly": _chronos("monash_electricity_hourly", "seen", "in-domain", 24, "energy"),
    "electricity_weekly": _chronos("monash_electricity_weekly", "seen", "in-domain", 8, "energy"),
    "kdd_cup_2018":       _chronos("monash_kdd_cup_2018", "seen", "in-domain", 48, "nature", note="air quality"),
    "taxi_30min":         _chronos("taxi_30min", "seen", "in-domain", 48, "transport"),
    "uber_tlc_hourly":    _chronos("uber_tlc_hourly", "seen", "in-domain", 24, "transport", sparse=True),
    "uber_tlc_daily":     _chronos("uber_tlc_daily", "seen", "in-domain", 7, "transport"),
    "rideshare":          _chronos("monash_rideshare", "seen", "in-domain", 24, "transport", column="price_mean",
                                   note="price_mean of 15 variables"),
    "temperature_rain":   _chronos("monash_temperature_rain", "seen", "in-domain", 30, "nature", column="t_mean",
                                   note="t_mean of 76 variables"),
    "taxi_1h":            _chronos("taxi_1h", "seen", "pretraining-only", 0, "transport"),
    "wind_farms_hourly":  _chronos("wind_farms_hourly", "seen", "pretraining-only", 0, "energy", sparse=True),
    "wind_farms_daily":   _chronos("wind_farms_daily", "seen", "pretraining-only", 0, "energy"),
    "solar_1h":           _chronos("solar_1h", "seen", "pretraining-only", 0, "energy", column="power_mw", sparse=True),
    "mexico_city_bikes":  _chronos("mexico_city_bikes", "seen", "pretraining-only", 0, "transport", sparse=True),
    # unseen: Chronos Benchmark II
    "traffic":            _chronos("monash_traffic", "unseen", "zero-shot", 0, "transport", note="road occupancy"),
    "m5":                 _chronos("m5", "unseen", "zero-shot", 0, "retail", sparse=True),
    "dominick":           _chronos("dominick", "unseen", "zero-shot", 0, "retail", sparse=True,
                                   note="weekly in the data (Table 3 says daily)"),
    "nn5_daily":          _chronos("nn5", "unseen", "zero-shot", 0, "finance", note="ATM withdrawals"),
    "fred_md":            _chronos("monash_fred_md", "unseen", "zero-shot", 0, "economics"),
    "covid_deaths":       _chronos("monash_covid_deaths", "unseen", "zero-shot", 0, "healthcare", sparse=True),
    "tourism_monthly":    _chronos("monash_tourism_monthly", "unseen", "zero-shot", 0, "tourism"),
    "m3_monthly":         _chronos("monash_m3_monthly", "unseen", "zero-shot", 0, "various",
                                   note="similar kind to M4 (M competitions), different collection"),
    # unseen: GIFT-Eval datasets new to Chronos
    "loop_seattle":       _gift("LOOP_SEATTLE/H", "unseen", "transport", note="road speeds"),
    "sz_taxi":            _gift("SZ_TAXI/H", "unseen", "transport", note="taxi speeds on roads, not trip counts"),
    "bitbrains_fast_storage": _gift("bitbrains_fast_storage/H", "unseen", "cloud", note="first of 2 variables"),
    "bitbrains_rnd":      _gift("bitbrains_rnd/H", "unseen", "cloud", note="first of 2 variables"),
    "hierarchical_sales": _gift("hierarchical_sales/D", "unseen", "retail"),
    "restaurant":         _gift("restaurant", "unseen", "retail", note="visitor counts"),
    # cousins
    "m4_quarterly":       _chronos("m4_quarterly", "cousin", "zero-shot", 0, "various", note="other M4 parts are seen"),
    "m4_yearly":          _chronos("m4_yearly", "cousin", "zero-shot", 0, "various", note="other M4 parts are seen"),
    "weather":            _chronos("monash_weather", "cousin", "zero-shot", 0, "nature",
                                   note="Australian stations, like the seen Temperature-Rain"),
}


# ---------------------------------------------------------------- loading

# GIFT-Eval uses old pandas frequency codes ("5T", "H", "M"); pandas 3 wants "5min", "h", "ME"
_OLD_CODES = {"T": "min", "H": "h", "S": "s", "M": "ME", "Q": "QE", "A": "YE", "Y": "YE"}


def _gift_offset(freq):
    number, unit, rest = re.fullmatch(r"(\d*)([A-Za-z]+)(.*)", freq).groups()
    return pd.tseries.frequencies.to_offset(number + _OLD_CODES.get(unit, unit) + rest)


def _chronos_files(path):
    # the dataset's Parquet files in the local Hugging Face cache (downloaded on first use; works offline afterwards)
    local = snapshot_download("autogluon/chronos_datasets", repo_type="dataset", allow_patterns=[f"{path}/*.parquet"])
    return sorted(Path(local, path).glob("*.parquet"))


def _gift_file(path):
    return Path(hf_hub_download("Salesforce/GiftEval", f"{path}/data-00000-of-00001.arrow", repo_type="dataset"))


def _load_chronos(path, column):
    files = _chronos_files(path)
    df = pd.concat([pd.read_parquet(f, columns=["timestamp", column]) for f in files], ignore_index=True)
    ts = df["timestamp"].iloc[0]
    return [np.asarray(v, dtype=np.float32) for v in df[column]], pd.Timestamp(ts[1]) - pd.Timestamp(ts[0])


def _load_gift(path):
    with pa.memory_map(str(_gift_file(path))) as f:
        rows = pa.ipc.open_stream(f).read_all().to_pylist()
    start = pd.Timestamp(rows[0]["start"])
    series = []
    for r in rows:
        values = np.asarray(r["target"], dtype=np.float32)
        series.append(values if values.ndim == 1 else values[0])
    return series, (start + _gift_offset(rows[0]["freq"])) - start


def parts_of(name, column):
    """One part label per series of a Chronos dataset (e.g. M4's domain), in the order load() returns the series."""
    c = ALL_DATASETS[name]
    if c["source"] != "chronos":
        raise ValueError(f"{name}: part labels only for Chronos datasets, not {c['source']}")
    files = _chronos_files(c["path"])
    df = pd.concat([pd.read_parquet(f, columns=[column]) for f in files], ignore_index=True)
    lab = df[column].astype(str).to_numpy()
    if df[column].isna().any() or len(set(lab)) < 2:
        raise ValueError(f"{name}.{column}: missing values or fewer than 2 parts")
    return lab


def load(name):
    """All series of a dataset (list of float32 arrays) and the time step between values."""
    c = ALL_DATASETS[name]
    if c["source"] == "local":
        return _load_local(name)
    if c["source"] == "chronos":
        return _load_chronos(c["path"], c["column"])
    return _load_gift(c["path"])


def download(name):
    """Fetch a dataset into the Hugging Face cache if needed, and return its local path (for RunRecord.add_data)."""
    c = ALL_DATASETS[name]
    if c["source"] == "local":
        return _local_file(name)
    if c["source"] == "chronos":
        return _chronos_files(c["path"])[0].parent
    return _gift_file(c["path"])


# ---------------------------------------------------------------- targets

def cut(y, H):
    """Drop the last H values (held out of Chronos's training for in-domain datasets)."""
    return y[: len(y) - H] if H else y


def valid_starts(y, own=OWN, future=MAX_FUTURE):
    """Indices where a future of this length may start: room for the own history, index >= FIRST_FUTURE,
    no missing value in the future, and a window (own history + future) that is not completely flat."""
    first, last = max(FIRST_FUTURE, own), len(y) - future
    if last < first:
        return np.array([], dtype=int)
    starts = np.arange(first, last + 1)
    gaps = np.concatenate([[0], np.cumsum(np.isnan(y))])
    starts = starts[gaps[starts + future] - gaps[starts] == 0]
    if len(starts) == 0:
        return starts
    windows = np.lib.stride_tricks.sliding_window_view(y, own + future)[starts - own]
    with np.errstate(invalid="ignore"):
        low, high = np.nanmin(windows, axis=1), np.nanmax(windows, axis=1)
    return starts[high != low]


@dataclass
class Targets:
    pool_index: list   # index of each target's series in load(name)
    start: list        # index where its future starts (in the cut series)
    history: list      # own history, OWN values
    future: list       # future, 16..64 values

    def __len__(self):
        return len(self.future)

    def window(self, i):
        """History + future of target i: what it contributes when used as a context example."""
        return np.concatenate([self.history[i], self.future[i]])


def select_targets(name, series, n=100, seed=0, own=OWN):
    """One window per series for n series, chosen at random (seeded), as in docs/codec-t5-defaults.md.

    The future is as long as the series allows (up to 64, at least 16). Its position is random among the
    valid positions for that length. Series without any valid position are passed over.
    """
    H = ALL_DATASETS[name]["H"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(series))
    pool_index, start, history, future = [], [], [], []
    for j in order:
        y = cut(series[j], H)
        k = min(MAX_FUTURE, len(y) - max(FIRST_FUTURE, own))
        if k < MIN_FUTURE:
            continue
        starts = valid_starts(y, own, k)
        if len(starts) == 0:
            continue
        s = int(rng.choice(starts))
        pool_index.append(int(j))
        start.append(s)
        history.append(y[s - own: s])
        future.append(y[s: s + k])
        if len(future) == n:
            break
    return Targets(pool_index, start, history, future)


# ================================================================ extra and fresh datasets (added 2026-11-03)
# docs/inference-validation-plan.md, section 4. Inference only; labels per model in metadata/model_labels.csv
# (the "label" field below follows the Chronos-T5 semantics of CATALOGUE).
#
# Source "local": data/extra/<name>.parquet, written by src/fetch_data.py, one row per series:
#   item_id (str), start (timestamp of the first value), freq (pandas code: "h", "D", "5min", ...),
#   values (list of float32; NaN = missing).
# fresh:        None, "new-source" (a source in no documented training corpus) or "seen-source" (a source seen in
#               training, values from after the models' release)
# period_start: load() drops every value before it, so every window (own history + future) lies at/after it.
#               None = the whole series (old-period data of a new source, and the additions).
#
# These entries are kept OUT of CATALOGUE on purpose: jobs without a "datasets" list run list(CATALOGUE), seeds
# use list(CATALOGUE).index(name), and prefetch.py loads every CATALOGUE entry. None of that changes.
# ALL_DATASETS = CATALOGUE followed by EXTRA_CATALOGUE (existing indices unchanged); load(), download() and
# select_targets() accept every name in it.

EXTRA_DIR = Path(__file__).resolve().parent.parent / "data" / "extra"
FRESH_START = "2026-01-01"   # the new period of the fresh API data (after every model's release we score)


def _local(label, group, domain, fresh=None, period_start=None, sparse=False, note="", H=0):
    return dict(source="local", path=None, column="values", label=label, group=group, H=H, domain=domain,
                sparse=sparse, note=note, fresh=fresh, period_start=period_start)


EXTRA_CATALOGUE = {
    # additions (old data, documented sources)
    "favorita_sales":      _local("unseen", "addition", "retail",
                                  note="GiftEvalPretrain favorita_sales, first 2000 series of shard 0; ~23% NaN"),
    "pems08":              _local("unseen", "addition", "transport",
                                  note="GiftEvalPretrain PEMS08, 5 min, flow (first of 3 variables)"),
    "electricity_15min":   _local("seen", "in-domain", "energy", H=24,
                                  note="chronos_datasets electricity_15min; same clients as electricity_hourly; "
                                       "Chronos Benchmark I (H = 24; fixed 2026-11-12, was pretraining-only, H = 0)"),
    "ushcn_daily":         _local("seen", "pretraining-only", "nature", note="chronos_datasets ushcn_daily, TMAX"),
    "london_smart_meters": _local("seen", "in-domain", "energy", H=48,
                                  note="chronos_datasets monash_london_smart_meters, 30 min (1000 of 5560 series); "
                                       "Chronos Benchmark I (H = 48; fixed 2026-11-12, was pretraining-only, H = 0)"),
    "wiki_daily_100k":     _local("seen", "pretraining-only", "web",
                                  note="chronos_datasets wiki_daily_100k (2000 of 100k series)"),
    "solar_gift_hourly":   _local("ambiguous", "addition", "energy", sparse=True,
                                  note="GIFT-Eval solar/H (137 Alabama plants); Chronos solar_1h may hold them"),
    "boom_hourly":         _local("unseen", "addition", "cloud",
                                  note="Datadog BOOM, hourly datasets, first variable of each"),
    # fresh, new source (old period: never public before 2026)
    "quitobench_hourly":   _local("fresh-new-source", "fresh", "cloud", fresh="new-source",
                                  note="QuitoBench hour config (Alipay traffic, 2021-2023, public since 2026-03), ind_1"),
    "sg_carpark":          _local("fresh-new-source", "fresh", "transport", fresh="new-source",
                                  note="TIME SG_Carpark (2025-01..05, public since 2026-02), 15 min -> hourly mean"),
    # fresh, new source, new period
    "energinet_2026":      _local("fresh-new-source", "fresh", "energy", fresh="new-source", period_start=FRESH_START,
                                  note="Energi Data Service ConsumptionDK3619IndustryHour, one series per DK36 code"),
    "usgs_discharge_2026": _local("fresh-new-source", "fresh", "nature", fresh="new-source", period_start=FRESH_START,
                                  note="USGS NWIS instantaneous discharge (00060), hourly mean, UTC"),
    # fresh, seen source, new period
    "wiki_pageviews_2026": _local("fresh-seen-source", "fresh", "web", fresh="seen-source", period_start=FRESH_START,
                                  note="Wikimedia pageviews, daily, articles of wiki_daily_100k"),
    "era5_2026":           _local("fresh-seen-source", "fresh", "nature", fresh="seen-source", period_start=FRESH_START,
                                  note="ERA5 2 m temperature via Open-Meteo archive, hourly"),
    "nyc_taxi_2026":       _local("fresh-seen-source", "fresh", "transport", fresh="seen-source",
                                  period_start=FRESH_START, note="NYC TLC yellow taxi pickups per zone and hour, Jan-Jun"),
    "ecobici_2026":        _local("fresh-seen-source", "fresh", "transport", fresh="seen-source",
                                  period_start=FRESH_START, sparse=True, note="Ecobici trips per station and hour"),
}
for _name, _c in EXTRA_CATALOGUE.items():
    _c["path"] = _name

# ================================================================ small datasets (added 2026-11-09, docs/nohist-plan.md)
# Left out of CATALOGUE for having fewer than 100 series; with datapoints (pieces of up to 512 values of a series, as
# CoDeC cuts a book into chunks) their few long series give enough targets. Labels = Chronos-T5 (Table 3 of arXiv
# 2403.07815): pedestrian_counts is in-domain (Benchmark I); ercot, exchange_rate, australian_electricity and ETT are
# zero-shot (Benchmark II); the GIFT-Eval-only ones are in no Chronos training list.
SMALL_CATALOGUE = {
    "pedestrian_counts":      _chronos("monash_pedestrian_counts", "seen", "in-domain", 48, "transport"),
    "ercot":                  _chronos("ercot", "unseen", "zero-shot", 0, "energy"),
    "exchange_rate":          _chronos("exchange_rate", "unseen", "zero-shot", 0, "finance"),
    "australian_electricity": _chronos("monash_australian_electricity", "unseen", "zero-shot", 0, "energy"),
    "ett1":                   _gift("ett1/H", "unseen", "energy", note="ETTh1, first of 7 variables; zero-shot for Chronos"),
    "ett2":                   _gift("ett2/H", "unseen", "energy", note="ETTh2, first of 7 variables; zero-shot for Chronos"),
    "m_dense":                _gift("M_DENSE/H", "unseen", "transport"),
    "bizitobs_service":       _gift("bizitobs_service", "unseen", "cloud", note="first variable"),
    "saugeenday":             _gift("saugeenday/D", "unseen", "nature", note="river flow, one series"),
}

# ================================================================ more 2026 twins (added 2026-11-18)
# Same source as a seen dataset, 2026 only (src/fetch_data.py, section "more twins"): non-member data of a seen
# dataset, for same-dataset non-member prefixes (ReCaLL) and twin tests. A separate dict appended last, so the
# positions of the datasets above in ALL_DATASETS (used in seeds) do not change. twin_of = the seen dataset.
def _twin(twin_of, domain, sparse=False, note=""):
    return dict(_local("fresh-seen-source", "fresh", domain, fresh="seen-source", period_start=FRESH_START,
                       sparse=sparse, note=note), twin_of=twin_of)


TWIN_CATALOGUE = {
    "uber_tlc_hourly_2026":   _twin("uber_tlc_hourly", "transport", sparse=True,
                                    note="NYC TLC high-volume FHV trips, Uber (HV0003), pickups per zone and hour"),
    "uber_tlc_daily_2026":    _twin("uber_tlc_daily", "transport", note="the same, per day"),
    "taxi_30min_2026":        _twin("taxi_30min", "transport",
                                    note="NYC yellow taxi pickups per zone and 30 min (zones, not the 1,214 locations)"),
    "pedestrian_counts_2026": _twin("pedestrian_counts", "transport",
                                    note="Melbourne Pedestrian Counting System, hourly, per sensor location"),
    "ushcn_daily_2026":       _twin("ushcn_daily", "nature", note="GHCN-Daily TMAX (deg F) of the USHCN stations"),
    "temperature_rain_2026":  _twin("temperature_rain", "nature",
                                    note="GHCN-Daily (TMAX + TMIN) / 2 of the same BoM stations; the original "
                                         "t_mean is close to, not equal to, this"),
    "kdd_cup_london_2026":    _twin("kdd_cup_2018", "nature",
                                    note="LAQN, the London sites and pollutants of KDD Cup 2018 (not Beijing)"),
    "wind_farms_hourly_2026": _twin("wind_farms_hourly", "energy",
                                    note="AEMO dispatch SCADA, hourly mean per unit (all units, as the original)"),
}
for _name, _c in TWIN_CATALOGUE.items():
    _c["path"] = _name

ALL_DATASETS = {**CATALOGUE, **EXTRA_CATALOGUE, **SMALL_CATALOGUE, **TWIN_CATALOGUE}


def _local_file(name):
    path = EXTRA_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `uv run python src/fetch_data.py {name}`")
    return path


def _load_local(name):
    df = pd.read_parquet(_local_file(name))
    offset = pd.tseries.frequencies.to_offset(df["freq"].iloc[0])
    first = pd.Timestamp(df["start"].iloc[0])
    step = (first + offset) - first
    period_start = ALL_DATASETS[name]["period_start"]
    series = []
    for start, values in zip(df["start"], df["values"]):
        y = np.asarray(values, dtype=np.float32)
        if period_start is not None:   # drop values before the new period
            skip = int(np.ceil((pd.Timestamp(period_start) - pd.Timestamp(start)) / step))
            y = y[max(skip, 0):]
        series.append(y)
    return series, step
