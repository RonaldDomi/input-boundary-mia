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


def load(name):
    """All series of a dataset (list of float32 arrays) and the time step between values."""
    c = CATALOGUE[name]
    if c["source"] == "chronos":
        return _load_chronos(c["path"], c["column"])
    return _load_gift(c["path"])


def download(name):
    """Fetch a dataset into the Hugging Face cache if needed, and return its local path (for RunRecord.add_data)."""
    c = CATALOGUE[name]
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
    H = CATALOGUE[name]["H"]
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
