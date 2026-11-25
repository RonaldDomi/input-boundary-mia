"""Fetch the extra and fresh datasets of docs/inference-validation-plan.md (section 4) into data/extra/<name>.parquet.

    uv run python src/fetch_data.py                          # every dataset
    uv run python src/fetch_data.py era5_2026 nyc_taxi_2026  # some
    uv run python src/fetch_data.py --limit 5 era5_2026      # a small test: about 5 series

Run on the workspace (network access), never inside a job; ts_data.load(name) then reads the files offline.
One function per dataset. Each writes data/extra/<name>.parquet (one row per series: item_id, start, freq, values as
float32 with NaN for missing) and data/extra/<name>.json (source, settings, fetch time). Raw downloads from the web
APIs are cached under data/raw_fresh/<name>/ (a rerun reuses them); Hugging Face files go to the Hugging Face cache.
Fresh data covers 2026 only (FRESH_START .. FRESH_END), so every window lies in the new period.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
EXTRA = ROOT / "data" / "extra"
RAW = ROOT / "data" / "raw_fresh"
FRESH_START = "2026-01-01"
FRESH_END = "2026-10-31"          # last day fetched from the 2026 APIs (fixed, so reruns give the same data)
USER_AGENT = "codec-ts-research/0.1 (time-series contamination study; python-urllib)"
SEED = 0


# ---------------------------------------------------------------- helpers

def write(name, rows, freq, meta):
    """rows: list of (item_id, start, values). Writes the Parquet file and a JSON sidecar."""
    EXTRA.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "item_id": pa.array([str(r[0]) for r in rows], pa.string()),
        "start": pa.array([_naive(r[1]) for r in rows], pa.timestamp("s")),
        "freq": pa.array([freq] * len(rows), pa.string()),
        "values": pa.array([np.asarray(r[2], dtype=np.float32) for r in rows], pa.list_(pa.float32())),
    })
    pq.write_table(table, EXTRA / f"{name}.parquet")
    lengths = [len(r[2]) for r in rows]
    meta = dict(name=name, fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), n_series=len(rows),
                freq=freq, length_min=min(lengths, default=0), length_max=max(lengths, default=0), **meta)
    (EXTRA / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"{name}: {len(rows)} series, length {meta['length_min']}..{meta['length_max']}, freq {freq}", flush=True)


def _naive(t):
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def http_get(url, headers=None, tries=6):
    """GET with a user agent; retries on 429/5xx, honouring Retry-After or 'Try again in N seconds'."""
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code == 404:
                raise
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise RuntimeError(f"{e.code} for {url}: {body[:300]}") from e
            m = re.search(r"in (\d+) seconds", body)
            wait = int(e.headers.get("Retry-After") or (m.group(1) if m else 0) or 30 * (attempt + 1))
            print(f"  {e.code}, waiting {wait + 1} s", flush=True)
            time.sleep(wait + 1)
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == tries - 1:
                raise
            print(f"  {e}, retrying", flush=True)
            time.sleep(10 * (attempt + 1))


def cached(name, filename, url, headers=None):
    """The raw file under data/raw_fresh/<name>/, downloaded once."""
    path = RAW / name / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(http_get(url, headers))
        tmp.rename(path)
    return path


def hourly_index(end_day=FRESH_END):
    return pd.date_range(FRESH_START, pd.Timestamp(end_day) + pd.Timedelta(hours=23), freq="h")


def _hf_parquet_rows(repo, files, columns, max_rows, limit):
    """Rows of a list of Parquet files in a HF dataset repo. limit: read row groups remotely until enough rows
    (no full download); otherwise download the files (HF cache) and read them whole."""
    out, fs = [], HfFileSystem()
    for f in files:
        if limit:
            pf = pq.ParquetFile(fs.open(f"datasets/{repo}/{f}"))
            for g in range(pf.num_row_groups):
                out.append(pf.read_row_group(g, columns=columns).to_pandas())
                if sum(map(len, out)) >= max_rows:
                    return pd.concat(out, ignore_index=True).head(max_rows)
        else:
            out.append(pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset"), columns=columns))
    return pd.concat(out, ignore_index=True)


def _chronos(name, path, column, limit, cap=None):
    """A dataset of autogluon/chronos_datasets: all series, or a seeded random `cap` of them."""
    repo = "autogluon/chronos_datasets"
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(path + "/") and f.endswith(".parquet"))
    df = _hf_parquet_rows(repo, files, ["id", "timestamp", column], limit or 10**9, bool(limit))
    if cap and not limit and len(df) > cap:
        df = df.iloc[np.sort(np.random.default_rng(SEED).choice(len(df), cap, replace=False))]
    ts = df["timestamp"].iloc[0]
    freq = pd.tseries.frequencies.to_offset(pd.Timestamp(ts[1]) - pd.Timestamp(ts[0])).freqstr.replace("24h", "D")
    rows = [(i, t[0], np.asarray(v, dtype=np.float32)) for i, t, v in zip(df["id"], df["timestamp"], df[column])]
    write(name, rows, freq, dict(source=f"hf:{repo}/{path}", column=column, files=files,
                                 cap=cap, limit=limit))


def _arrow_rows(repo, path, limit=None, stream=False, max_rows=None):
    """Rows (dicts) of an Arrow stream file in a HF dataset repo; stream=True reads record batches remotely."""
    if stream:
        rows = []
        with HfFileSystem().open(f"datasets/{repo}/{path}", block_size=2**22) as f:
            for batch in pa.ipc.open_stream(f):
                rows += batch.to_pylist()
                if len(rows) >= (limit or max_rows):
                    break
        return rows[: limit or max_rows]
    with pa.memory_map(hf_hub_download(repo, path, repo_type="dataset")) as f:
        rows = pa.ipc.open_stream(f).read_all().to_pylist()
    return rows[:limit] if limit else rows


def _freq(code):
    """pandas-3 code for an old GluonTS frequency code ("5T" -> "5min", "H" -> "h")."""
    number, unit = re.fullmatch(r"(\d*)([A-Za-z]+)", code).groups()
    return number + {"T": "min", "H": "h", "S": "s"}.get(unit, unit)


# ---------------------------------------------------------------- additions (Hugging Face)

def favorita_sales(limit=None):
    """GiftEvalPretrain favorita_sales: stream the first shard, keep the first 2000 series (daily store x item sales)."""
    repo, path = "Salesforce/GiftEvalPretrain", "favorita_sales/data-00000-of-00002.arrow"
    rows = _arrow_rows(repo, path, limit, stream=True, max_rows=2000)
    write("favorita_sales", [(r["item_id"], r["start"], r["target"]) for r in rows], _freq(rows[0]["freq"]),
          dict(source=f"hf:{repo}/{path}", note="first record batches of the first shard", limit=limit))


def pems08(limit=None):
    """GiftEvalPretrain PEMS08 (Caltrans PeMS district 8, 5 min): 170 sensors, variable 0 (flow)."""
    repo, path = "Salesforce/GiftEvalPretrain", "PEMS08/data-00000-of-00001.arrow"
    rows = _arrow_rows(repo, path, limit)
    write("pems08", [(r["item_id"], r["start"], np.asarray(r["target"][0])) for r in rows], _freq(rows[0]["freq"]),
          dict(source=f"hf:{repo}/{path}", variable="0 of 3 (flow)", limit=limit))


def electricity_15min(limit=None):
    _chronos("electricity_15min", "electricity_15min", "consumption_kW", limit)


def ushcn_daily(limit=None):
    _chronos("ushcn_daily", "ushcn_daily", "TMAX", limit)


def london_smart_meters(limit=None):
    _chronos("london_smart_meters", "monash_london_smart_meters", "target", limit, cap=1000)


def wiki_daily_100k(limit=None):
    _chronos("wiki_daily_100k", "wiki_daily_100k", "target", limit, cap=2000)


def solar_gift_hourly(limit=None):
    """GIFT-Eval solar/H: 137 photovoltaic plants in Alabama, 2006."""
    repo, path = "Salesforce/GiftEval", "solar/H/data-00000-of-00001.arrow"
    rows = _arrow_rows(repo, path, limit)
    write("solar_gift_hourly", [(r["item_id"], r["start"], r["target"]) for r in rows], _freq(rows[0]["freq"]),
          dict(source=f"hf:{repo}/{path}", limit=limit))


def boom_hourly(limit=None):
    """Datadog BOOM: every hourly dataset (ds-*-H, 378), the first variable of each."""
    repo = "Datadog/BOOM"
    folders = sorted((e.path for e in HfApi().list_repo_tree(repo, repo_type="dataset")
                      if e.path.startswith("ds-") and e.path.endswith("-H")), key=lambda p: int(p.split("-")[1]))
    rows = []
    for folder in folders[:limit] if limit else folders:
        for r in _arrow_rows(repo, f"{folder}/data-00000-of-00001.arrow"):
            target = r["target"]
            values = target[0] if target and isinstance(target[0], list) else target
            rows.append((folder, r["start"], values))
    write("boom_hourly", rows, "h", dict(source=f"hf:{repo} ds-*-H", variable="first", limit=limit))


# ---------------------------------------------------------------- fresh, new source

def quitobench_hourly(limit=None):
    """QuitoBench hour config: 517 series of Alipay application traffic (2021-11 .. 2023-08), variable ind_1."""
    repo, path = "hq-bench/quitobench", "v20260315/test_hour-00001-of-00001.parquet"
    cols = ["item_id", "date_time", "ind_1"]
    if limit:   # first row group only; drop the last item, which may continue in the next row group
        df = pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}/{path}")).read_row_group(0, columns=cols).to_pandas()
        df = df[df["item_id"].isin(df["item_id"].unique()[:-1][:limit])]
    else:
        df = pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"), columns=cols)
    rows = []
    for item, g in df.sort_values(["item_id", "date_time"]).groupby("item_id", sort=True):
        s = g.set_index("date_time")["ind_1"]
        s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="h"))
        rows.append((item, s.index[0], s.to_numpy()))
    write("quitobench_hourly", rows, "h", dict(source=f"hf:{repo}/{path}", variable="ind_1", limit=limit))


def sg_carpark(limit=None):
    """TIME SG_Carpark: available lots of 354 Singapore car parks, 15 min (2025-01 .. 2025-05) -> hourly mean."""
    repo, path = "Real-TSF/TIME", "SG_Carpark/15T/data-00000-of-00001.arrow"
    rows = []
    for r in _arrow_rows(repo, path, limit):
        idx = pd.date_range(r["start"], periods=len(r["target"]), freq="15min")
        s = pd.Series(np.asarray(r["target"], dtype=float), index=idx)
        h = s.groupby(s.index.floor("h")).mean()
        h = h.reindex(pd.date_range(h.index[0], h.index[-1], freq="h"))
        rows.append((r["item_id"], h.index[0], h.to_numpy()))
    write("sg_carpark", rows, "h", dict(source=f"hf:{repo}/{path}", aggregation="hourly mean of 15 min values",
                                        limit=limit))


def energinet_2026(limit=None):
    """Energi Data Service ConsumptionDK3619IndustryHour: hourly electricity consumption per DK36 industry code
    (Denmark), 2026. The API allows few requests: one request for the whole period, cached."""
    ds, end = "ConsumptionDK3619IndustryHour", (pd.Timestamp(FRESH_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    url = (f"https://api.energidataservice.dk/dataset/{ds}?start={FRESH_START}T00:00&end={end}T00:00"
           f"&columns=TimeUTC,DK36Code,Consumption_MWh&sort=TimeUTC&limit=0")
    records = json.loads(cached("energinet_2026", f"{ds}_{FRESH_START}_{FRESH_END}.json", url).read_bytes())["records"]
    df = pd.DataFrame(records)
    df["TimeUTC"] = pd.to_datetime(df["TimeUTC"])
    wide = df.pivot_table(index="TimeUTC", columns="DK36Code", values="Consumption_MWh", aggfunc="sum")
    wide = wide.reindex(pd.date_range(FRESH_START, wide.index.max(), freq="h"))   # data end at the last update
    wide = wide.loc[:, wide.notna().mean() >= 0.9]   # drops the code "-" (a few hours only)
    codes = list(wide.columns)[:limit] if limit else list(wide.columns)
    rows = [(c, wide.index[0], wide[c].to_numpy()) for c in codes]
    write("energinet_2026", rows, "h", dict(source=url, dataset=ds, last_hour=str(wide.index.max()), limit=limit))


# 25 states across the US (climates and regions); 4 sites each = 100 sites
USGS_STATES = ["al", "az", "ca", "co", "fl", "ga", "id", "il", "ks", "ky", "la", "md", "mn", "mo", "mt", "nc", "nm",
               "ny", "oh", "or", "pa", "tn", "tx", "va", "wa"]
_TZ = {"EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
       "AKST": -9, "AKDT": -8, "HST": -10, "UTC": 0, "GMT": 0}


def _rdb(text):
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 2:
        return pd.DataFrame()
    return pd.DataFrame([ln.split("\t") for ln in lines[2:]], columns=lines[0].split("\t"))


def usgs_discharge_2026(limit=None, per_state=4, min_coverage=0.9):
    """USGS NWIS instantaneous discharge (parameter 00060) of active stream sites, 2026, hourly mean in UTC.
    Sites: per state, a seeded random order of the active sites with discharge data; the first `per_state` with
    at least 90% of the hours present."""
    rng = np.random.default_rng(SEED)
    index = hourly_index()
    rows, want = [], limit or per_state * len(USGS_STATES)
    for state in USGS_STATES:
        url = (f"https://waterservices.usgs.gov/nwis/site/?format=rdb&stateCd={state}&parameterCd=00060"
               f"&siteType=ST&siteStatus=active&hasDataTypeCd=iv")
        sites = _rdb(cached("usgs_discharge_2026", f"sites_{state}.rdb", url).read_text())["site_no"].tolist()
        taken = 0
        for site in rng.permutation(sites):
            if taken == (limit or per_state) or len(rows) == want:
                break
            url = (f"https://nwis.waterservices.usgs.gov/nwis/iv/?format=rdb&sites={site}&parameterCd=00060"
                   f"&startDT={FRESH_START}T00:00Z&endDT={FRESH_END}T23:59Z")
            try:
                df = _rdb(cached("usgs_discharge_2026", f"iv_{site}.rdb", url).read_text())
            except (urllib.error.HTTPError, RuntimeError):   # RuntimeError: 503 after retries (site 09513860, 2026-11-05)
                continue
            value_cols = [c for c in df.columns if c.endswith("_00060")]
            if df.empty or not value_cols:
                continue
            t = pd.to_datetime(df["datetime"]) - pd.to_timedelta(df["tz_cd"].map(_TZ), unit="h")
            v = pd.to_numeric(df[value_cols[0]], errors="coerce")
            s = v.groupby(t.dt.floor("h")).mean().reindex(index)
            if s.notna().mean() >= min_coverage:
                rows.append((site, index[0], s.to_numpy()))
                taken += 1
            time.sleep(0.5)
        if len(rows) == want:
            break
    write("usgs_discharge_2026", rows, "h", dict(source="https://nwis.waterservices.usgs.gov/nwis/iv/ (00060)",
                                                 states=USGS_STATES, per_state=per_state,
                                                 min_coverage=min_coverage, limit=limit))


# ---------------------------------------------------------------- fresh, seen source

def wiki_pageviews_2026(limit=None, n=300, min_median=100):
    """Wikimedia pageviews (en.wikipedia, all-access, all-agents), daily, 2026, for articles of Chronos's
    wiki_daily_100k (the same series, new period). Candidates: one row group from each of the 5 shards
    (5000 articles); kept: median of the last 365 days >= 100 views; then a seeded random sample of n."""
    repo, fs = "autogluon/chronos_datasets", HfFileSystem()
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith("wiki_daily_100k/") and f.endswith(".parquet"))
    cands = []
    for f in files[:1] if limit else files:
        pf = pq.ParquetFile(fs.open(f"datasets/{repo}/{f}"))
        df = pf.read_row_group(pf.num_row_groups // 2, columns=["page_name", "target"]).to_pandas()
        med = df["target"].map(lambda v: np.nanmedian(np.asarray(v, dtype=float)[-365:]))
        cands += df.loc[med >= min_median, "page_name"].tolist()
    titles = list(np.random.default_rng(SEED).permutation(cands))[: limit or n]
    end = FRESH_END.replace("-", "")
    index = pd.date_range(FRESH_START, FRESH_END, freq="D")
    rows = []
    for title in titles:
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/all-agents/"
               f"{urllib.parse.quote(title, safe='')}/daily/{FRESH_START.replace('-', '')}00/{end}00")
        try:
            items = json.loads(cached("wiki_pageviews_2026", hashlib.md5(title.encode()).hexdigest() + ".json",
                                      url).read_bytes())["items"]
        except urllib.error.HTTPError:
            continue
        s = pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in items}, dtype=float).reindex(index)
        rows.append((title, index[0], s.to_numpy()))
        time.sleep(0.1)
    write("wiki_pageviews_2026", rows, "D", dict(source="https://wikimedia.org/api/rest_v1/metrics/pageviews",
                                                candidates=len(cands), min_median=min_median, limit=limit))


def era5_2026(limit=None, n=150, batch=10):
    """ERA5 2 m temperature (Open-Meteo archive API, models=era5), hourly, 2026, at n seeded random locations
    (uniform on the sphere between 60 S and 75 N). Batches of 10 locations, 20 s apart (API limit 600 calls/min)."""
    rng = np.random.default_rng(SEED)
    lat = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(-60)), np.sin(np.radians(75)), n))).round(2)
    lon = rng.uniform(-180, 180, n).round(2)
    n = limit or n
    index = hourly_index()
    rows = []
    for b in range(0, n, batch):
        la, lo = lat[b: min(b + batch, n)], lon[b: min(b + batch, n)]
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=" + ",".join(map(str, la)) +
               "&longitude=" + ",".join(map(str, lo)) + f"&start_date={FRESH_START}&end_date={FRESH_END}"
               "&hourly=temperature_2m&models=era5&timezone=GMT")
        path = RAW / "era5_2026" / f"batch_{b:04d}_{len(la)}.json"
        fresh = not path.exists()
        out = json.loads(cached("era5_2026", path.name, url).read_bytes())
        for k, loc in enumerate(out if isinstance(out, list) else [out]):
            s = pd.Series(loc["hourly"]["temperature_2m"], index=pd.to_datetime(loc["hourly"]["time"]), dtype=float)
            rows.append((f"{la[k]}_{lo[k]}", index[0], s.reindex(index).to_numpy()))
        if fresh and b + batch < n:
            time.sleep(20)
    write("era5_2026", rows, "h", dict(source="https://archive-api.open-meteo.com/v1/archive (models=era5)",
                                       variable="temperature_2m", limit=limit))


def nyc_taxi_2026(limit=None, n=150, months=6):
    """NYC TLC yellow taxi trips, Jan..Jun 2026: pickups per taxi zone and hour (local time), the n busiest zones."""
    months = 1 if limit else months
    counts = []
    for m in range(1, months + 1):
        f = f"yellow_tripdata_2026-{m:02d}.parquet"
        path = cached("nyc_taxi_2026", f, f"https://d37ci6vzurychx.cloudfront.net/trip-data/{f}")
        df = pd.read_parquet(path, columns=["tpep_pickup_datetime", "PULocationID"])
        t = df["tpep_pickup_datetime"]
        df = df[(t >= f"2026-{m:02d}-01") & (t < pd.Timestamp(f"2026-{m:02d}-01") + pd.offsets.MonthBegin(1))]
        counts.append(df.groupby([df["tpep_pickup_datetime"].dt.floor("h"), "PULocationID"]).size())
    c = pd.concat(counts).unstack(fill_value=0)
    index = pd.date_range(FRESH_START, pd.Timestamp(f"2026-{months:02d}-01") + pd.offsets.MonthBegin(1)
                          - pd.Timedelta(hours=1), freq="h")
    c = c.reindex(index, fill_value=0).fillna(0)
    c = c.drop(columns=[z for z in (264, 265) if z in c.columns])   # unknown zones
    zones = c.sum().sort_values(ascending=False).index[: limit or n]
    rows = [(f"zone_{z}", index[0], c[z].to_numpy()) for z in zones]
    write("nyc_taxi_2026", rows, "h", dict(source="https://d37ci6vzurychx.cloudfront.net/trip-data/ yellow 2026",
                                           months=months, limit=limit))


def ecobici_2026(limit=None, n=300):
    """Ecobici (Mexico City bike share) open data, 2026: trips started per station and hour, the n busiest stations.
    Monthly CSV links are read from the open-data page."""
    page = http_get("https://ecobici.cdmx.gob.mx/datos-abiertos/").decode("utf-8", "replace")
    links = {}
    for href in re.findall(r'href="([^"]+\.csv)"', page):
        m = re.search(r"2026-(\d\d)", href)
        if m and m.group(1) not in links:
            links[m.group(1)] = urllib.parse.urljoin("https://ecobici.cdmx.gob.mx/", href)
    months = sorted(links)[:1] if limit else sorted(links)
    counts = []
    for mm in months:
        path = cached("ecobici_2026", f"2026-{mm}.csv", links[mm])
        df = pd.read_csv(path, usecols=["Ciclo_Estacion_Retiro", "Fecha_Retiro", "Hora_Retiro"], dtype=str)
        t = pd.to_datetime(df["Fecha_Retiro"] + " " + df["Hora_Retiro"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        keep = (t.dt.year == 2026) & (t.dt.month == int(mm))
        counts.append(df[keep].groupby([t[keep].dt.floor("h"), df.loc[keep, "Ciclo_Estacion_Retiro"].str.strip()])
                      .size())
    c = pd.concat(counts).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    last = pd.Timestamp(f"2026-{months[-1]}-01") + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1)
    index = pd.date_range(FRESH_START, last, freq="h")
    c = c.reindex(index, fill_value=0).fillna(0)
    stations = c.sum().sort_values(ascending=False).index[: limit or n]
    rows = [(f"station_{s}", index[0], c[s].to_numpy()) for s in stations]
    write("ecobici_2026", rows, "h", dict(source="https://ecobici.cdmx.gob.mx/datos-abiertos/",
                                          months=[links[m] for m in months], limit=limit))


# ---------------------------------------------------------------- fresh, seen source: more twins (added 2026-11-18)
# Same source (and, where it can be matched, the same series) as a seen dataset, 2026 only, so the data are
# non-members for every model we score. Used as same-dataset non-member prefixes (ReCaLL) and as twins.

class _HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests: pyarrow then fetches only the footer and the column
    chunks it reads (an FHVHV month is ~500 MB; the three columns used are a small part of it)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})

        def length():
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        self.size = self._retry(length)

    @staticmethod
    def _retry(call, tries=6):
        """CloudFront answers some bursts of range requests with 403 for a while (2026-11-18): wait and retry."""
        for attempt in range(tries):
            try:
                return call()
            except (urllib.error.HTTPError, RuntimeError) as e:
                if "403" not in str(e) or attempt == tries - 1:
                    raise
                print(f"  403, waiting {60 * (attempt + 1)} s", flush=True)
                time.sleep(60 * (attempt + 1))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._retry(lambda: http_get(self.url, {"Range": f"bytes={self.pos}-{self.pos + n - 1}"}))
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _coverage_rows(wide, min_coverage, limit=None):
    """(id, start, values) for the columns of a time x series frame with at least min_coverage values present."""
    keep = [c for c in wide.columns if wide[c].notna().mean() >= min_coverage and wide[c].nunique() > 1]
    return [(c, wide.index[0], wide[c].to_numpy()) for c in keep[: limit or None]]


UBER_MONTHS = 9   # 2026-01 .. 2026-09: the FHVHV months published by 2026-11-18


def _uber_counts(limit):
    """Uber (licence HV0003) pickups per taxi zone and hour (local time), from the NYC TLC high-volume FHV trip
    records of 2026; per month cached as counts (the trip files are read remotely, three columns only)."""
    counts = []
    for m in range(1, (1 if limit else UBER_MONTHS) + 1):
        cache = RAW / "uber_tlc_2026" / f"counts_2026-{m:02d}.parquet"
        if cache.exists() and not limit:
            counts.append(pd.read_parquet(cache)["n"])
            continue
        url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2026-{m:02d}.parquet"
        pf = pq.ParquetFile(_HttpRangeFile(url))
        part = []
        for g in range(2 if limit else pf.num_row_groups):
            df = pf.read_row_group(g, columns=["hvfhs_license_num", "pickup_datetime", "PULocationID"]).to_pandas()
            df = df[df["hvfhs_license_num"] == "HV0003"]
            t = df["pickup_datetime"]
            df = df[(t >= f"2026-{m:02d}-01") & (t < pd.Timestamp(f"2026-{m:02d}-01") + pd.offsets.MonthBegin(1))]
            part.append(df.groupby([df["pickup_datetime"].dt.floor("h"), "PULocationID"]).size())
        c = pd.concat(part).groupby(level=[0, 1]).sum().rename("n")
        if not limit:
            cache.parent.mkdir(parents=True, exist_ok=True)
            c.to_frame().to_parquet(cache)
        counts.append(c)
        print(f"  uber 2026-{m:02d}: {int(c.sum()):,} pickups", flush=True)
    c = pd.concat(counts).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    months = 1 if limit else UBER_MONTHS
    index = pd.date_range(FRESH_START, pd.Timestamp(f"2026-{months:02d}-01") + pd.offsets.MonthBegin(1)
                          - pd.Timedelta(hours=1), freq="h")
    c = c.reindex(index, fill_value=0).fillna(0)
    return c.drop(columns=[z for z in (264, 265) if z in c.columns]), months   # unknown zones


def uber_tlc_hourly_2026(limit=None):
    """Twin of uber_tlc_hourly (Uber pickups per NYC taxi zone and hour, Jan-Jun 2015): the same zones, 2026.
    Zones without any pickup are dropped."""
    c, months = _uber_counts(limit)
    zones = [z for z in sorted(c.columns) if c[z].sum() > 0][: limit or None]
    write("uber_tlc_hourly_2026", [(f"location_{z:03d}", c.index[0], c[z].to_numpy()) for z in zones], "h",
          dict(source="https://d37ci6vzurychx.cloudfront.net/trip-data/ fhvhv 2026, hvfhs_license_num HV0003 (Uber)",
               twin_of="uber_tlc_hourly", months=months, limit=limit))


def uber_tlc_daily_2026(limit=None):
    """Twin of uber_tlc_daily: the hourly counts of uber_tlc_hourly_2026 summed per day."""
    c, months = _uber_counts(limit)
    d = c.groupby(c.index.floor("D")).sum()
    zones = [z for z in sorted(d.columns) if d[z].sum() > 0][: limit or None]
    write("uber_tlc_daily_2026", [(f"location_{z:03d}", d.index[0], d[z].to_numpy()) for z in zones], "D",
          dict(source="https://d37ci6vzurychx.cloudfront.net/trip-data/ fhvhv 2026, hvfhs_license_num HV0003 (Uber)",
               twin_of="uber_tlc_daily", months=months, limit=limit))


def taxi_30min_2026(limit=None, n=150, months=6):
    """Twin of taxi_30min (NYC yellow taxi pickups per 30 min at 1,214 locations, January 2015/2016): yellow taxi
    pickups per taxi zone and 30 min, Jan..Jun 2026, the n busiest zones (the same raw files and zones as
    nyc_taxi_2026). Pickup coordinates are no longer published, so the series are zones, not the 1,214 locations."""
    months = 1 if limit else months
    counts = []
    for m in range(1, months + 1):
        f = f"yellow_tripdata_2026-{m:02d}.parquet"
        path = cached("nyc_taxi_2026", f, f"https://d37ci6vzurychx.cloudfront.net/trip-data/{f}")
        df = pd.read_parquet(path, columns=["tpep_pickup_datetime", "PULocationID"])
        t = df["tpep_pickup_datetime"]
        df = df[(t >= f"2026-{m:02d}-01") & (t < pd.Timestamp(f"2026-{m:02d}-01") + pd.offsets.MonthBegin(1))]
        counts.append(df.groupby([df["tpep_pickup_datetime"].dt.floor("30min"), "PULocationID"]).size())
    c = pd.concat(counts).unstack(fill_value=0)
    index = pd.date_range(FRESH_START, pd.Timestamp(f"2026-{months:02d}-01") + pd.offsets.MonthBegin(1)
                          - pd.Timedelta(minutes=30), freq="30min")
    c = c.reindex(index, fill_value=0).fillna(0)
    c = c.drop(columns=[z for z in (264, 265) if z in c.columns])
    zones = c.sum().sort_values(ascending=False).index[: limit or n]
    write("taxi_30min_2026", [(f"zone_{z}", index[0], c[z].to_numpy()) for z in zones], "30min",
          dict(source="https://d37ci6vzurychx.cloudfront.net/trip-data/ yellow 2026", twin_of="taxi_30min",
               months=months, limit=limit))


def pedestrian_counts_2026(limit=None, min_coverage=0.9):
    """Twin of pedestrian_counts (City of Melbourne Pedestrian Counting System, hourly counts per sensor,
    2009-2018): the same counting system, hourly counts per sensor location (both directions), local time, 2026.
    Sensors with at least 90% of the hours present. The original's sensor ids are not published, so the
    sensors are not matched one by one."""
    ds = "pedestrian-counting-system-monthly-counts-per-hour"
    where = f"sensing_date>=date'{FRESH_START}' AND sensing_date<=date'{FRESH_END}'"
    url = (f"https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/{ds}/exports/csv?"
           + urllib.parse.urlencode({"select": "location_id,sensing_date,hourday,pedestriancount", "where": where,
                                     "limit": 20000 if limit else -1, "delimiter": ","}))
    path = cached("pedestrian_counts_2026", f"counts_{FRESH_START}_{FRESH_END}{'_test' if limit else ''}.csv", url)
    df = pd.read_csv(path)
    df["t"] = pd.to_datetime(df["sensing_date"]) + pd.to_timedelta(df["hourday"], unit="h")
    wide = df.pivot_table(index="t", columns="location_id", values="pedestriancount", aggfunc="sum")
    wide = wide.reindex(hourly_index())
    rows = _coverage_rows(wide, 0 if limit else min_coverage, limit)
    write("pedestrian_counts_2026", [(f"location_{c}", t, v) for c, t, v in rows], "h",
          dict(source=f"https://data.melbourne.vic.gov.au/ {ds}", twin_of="pedestrian_counts",
               min_coverage=min_coverage, limit=limit))


def _chronos_column(path, columns):
    """Some scalar columns of a dataset of autogluon/chronos_datasets, read remotely."""
    repo, fs = "autogluon/chronos_datasets", HfFileSystem()
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith(path + "/") and f.endswith(".parquet"))
    return pd.concat([pq.read_table(fs.open(f"datasets/{repo}/{f}"), columns=columns).to_pandas() for f in files],
                     ignore_index=True)


def _ghcn_daily(name, stations, types, units, limit, batch=25, start=FRESH_START, end=FRESH_END):
    """NOAA GHCN-Daily values (NCEI access API) of some stations (default: 2026): {data type: day x station frame}."""
    stations = stations[:limit] if limit else stations
    out = []
    for b in range(0, len(stations), batch):
        part = stations[b: b + batch]
        url = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=" + ",".join(part)
               + f"&startDate={start}&endDate={end}&dataTypes={','.join(types)}&units={units}&format=json")
        path = RAW / name / f"batch_{b:05d}_{len(part)}.json"
        fresh = not path.exists()
        out += json.loads(cached(name, path.name, url).read_bytes())
        if fresh:
            time.sleep(1)
    index = pd.date_range(start, end, freq="D")
    if not out:                                   # none of the stations has data in the period
        return {t: pd.DataFrame(index=index) for t in types}
    df = pd.DataFrame(out)
    df["DATE"] = pd.to_datetime(df["DATE"])
    return {t: df.pivot_table(index="DATE", columns="STATION", values=t, aggfunc="first")
            .apply(pd.to_numeric, errors="coerce").reindex(index) if t in df else pd.DataFrame(index=index)
            for t in types}


def ushcn_daily_2026(limit=None, min_coverage=0.9):
    """Twin of ushcn_daily (USHCN daily maximum temperature, deg F, 1,218 stations, up to 2014): the same stations
    (GHCN-Daily id USC00 + coop id), TMAX in deg F, 2026; stations with at least 90% of the days present."""
    meta = _chronos_column("ushcn_daily", ["id", "coop_id"])
    ids = [f"USC00{int(c):06d}" for c in meta["coop_id"]]
    wide = _ghcn_daily("ushcn_daily_2026", ids, ["TMAX"], "standard", limit)["TMAX"]
    rows = _coverage_rows(wide, min_coverage)
    write("ushcn_daily_2026", rows, "D", dict(source="https://www.ncei.noaa.gov/access/services/data/v1 "
                                                     "daily-summaries TMAX (deg F)", twin_of="ushcn_daily",
                                              stations_asked=len(ids[:limit] if limit else ids),
                                              min_coverage=min_coverage, limit=limit))


def temperature_rain_2026(limit=None, min_coverage=0.9):
    """Twin of temperature_rain (Australian Bureau of Meteorology stations, daily mean temperature t_mean,
    2015-2017): the same stations (GHCN-Daily id ASN + 8-digit BoM number), (TMAX + TMIN) / 2 in deg C, 2026;
    stations with at least 90% of the days present. Approximation: the original t_mean is not exactly
    (max + min) / 2 (correlation 0.99 on the original, differences up to 3 deg C)."""
    meta = _chronos_column("monash_temperature_rain", ["id"])
    ids = [f"ASN{int(i):08d}" for i in meta["id"]]
    d = _ghcn_daily("temperature_rain_2026", ids, ["TMAX", "TMIN"], "metric", limit)
    rows = _coverage_rows((d["TMAX"] + d["TMIN"]) / 2, min_coverage)
    write("temperature_rain_2026", rows, "D",
          dict(source="https://www.ncei.noaa.gov/access/services/data/v1 daily-summaries (TMAX + TMIN) / 2 (deg C)",
               twin_of="temperature_rain", stations_asked=len(ids[:limit] if limit else ids),
               min_coverage=min_coverage, limit=limit))


def kdd_cup_london_2026(limit=None, min_coverage=0.8):
    """Twin of the London part of kdd_cup_2018 (London Air Quality Network sites, hourly NO2, PM10, PM2.5,
    2017-2018; 60 of its 270 series): the same sites and pollutants, hourly (GMT), 2026, from the LAQN API.
    Series with at least 80% of the hours present. The Beijing part (210 series) has no open source."""
    meta = _chronos_column("monash_kdd_cup_2018", ["id", "city", "station", "measurement"])
    pairs = [(s, m) for s, m, c in zip(meta["station"], meta["measurement"], meta["city"]) if c == "London"]
    pairs = pairs[:limit] if limit else pairs
    end = (pd.Timestamp(FRESH_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    index = hourly_index()
    cols = {}
    for site, m in pairs:
        species = {"PM2.5": "PM25"}.get(m, m)
        url = (f"https://api.erg.ic.ac.uk/AirQuality/Data/SiteSpecies/SiteCode={site}/SpeciesCode={species}/"
               f"StartDate={FRESH_START}/EndDate={end}/Json")
        path = RAW / "kdd_cup_london_2026" / f"{site}_{species}.json"
        fresh = not path.exists()
        data = json.loads(cached("kdd_cup_london_2026", path.name, url).read_bytes())["RawAQData"].get("Data") or []
        s = pd.Series({pd.Timestamp(r["@MeasurementDateGMT"]): r["@Value"] for r in data}, dtype=object)
        cols[f"{site}_{m}"] = pd.to_numeric(s, errors="coerce").reindex(index)
        if fresh:
            time.sleep(0.5)
    rows = _coverage_rows(pd.DataFrame(cols, index=index), min_coverage)
    write("kdd_cup_london_2026", rows, "h",
          dict(source="https://api.erg.ic.ac.uk/AirQuality (LAQN)", twin_of="kdd_cup_2018 (London part)",
               series_asked=len(pairs), min_coverage=min_coverage, limit=limit))


def wind_farms_hourly_2026(limit=None, min_coverage=0.9):
    """Twin of wind_farms_hourly (AEMO dispatch SCADA of 337 units, Aug 2019 - Jul 2020): the same AEMO feed
    (DISPATCH UNIT_SCADA, 5 min MW per unit), hourly mean per unit, NEM time (UTC+10), 2026. Every unit, not only
    wind farms: the original also holds units that cannot be wind farms (capacity factors near 0.9). Units with
    at least 90% of the hours present and not constant."""
    days = pd.date_range(FRESH_START, FRESH_END, freq="D")[: 2 if limit else None]
    sums = []   # per day: (hour, unit) -> sum and count of the 5 min values (a whole year of 5 min records is ~10 GB)
    for day in days:
        f = f"PUBLIC_DISPATCHSCADA_{day:%Y%m%d}.zip"
        path = cached("wind_farms_hourly_2026", f, f"https://nemweb.com.au/Reports/ARCHIVE/Dispatch_SCADA/{f}")
        recs = []
        with zipfile.ZipFile(path) as outer:
            for inner_name in outer.namelist():
                with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                    for member in inner.namelist():
                        text = io.TextIOWrapper(inner.open(member), encoding="utf-8")
                        recs += [(r[4], r[5], r[6]) for r in csv.reader(text) if r[:3] == ["D", "DISPATCH", "UNIT_SCADA"]]
        df = pd.DataFrame(recs, columns=["end", "duid", "mw"])
        df["hour"] = (pd.to_datetime(df["end"], format="%Y/%m/%d %H:%M:%S") - pd.Timedelta(minutes=5)).dt.floor("h")
        df["mw"] = pd.to_numeric(df["mw"], errors="coerce")
        sums.append(df.groupby(["hour", "duid"])["mw"].agg(["sum", "count"]))
    g = pd.concat(sums).groupby(level=[0, 1]).sum()   # an hour can span two daily files
    wide = (g["sum"] / g["count"].where(g["count"] > 0)).unstack()
    wide = wide.reindex(pd.date_range(FRESH_START, days[-1] + pd.Timedelta(hours=23), freq="h"))
    rows = _coverage_rows(wide, min_coverage, limit)
    write("wind_farms_hourly_2026", rows, "h",
          dict(source="https://nemweb.com.au/Reports/ARCHIVE/Dispatch_SCADA/ (UNIT_SCADA, hourly mean)",
               twin_of="wind_farms_hourly", units_seen=int(wide.shape[1]), min_coverage=min_coverage, limit=limit))


# ---------------------------------------------------------------- same-period non-members (added 2026-11-18)
# Other series of a seen dataset's source from the SAME period as its trained data, never in Chronos's training
# lists: non-member prefixes that differ from the member ones only in membership, not in period (the prefix-swap
# runs, docs/context-perturbation-mia.html).

def _wiki_100k_names():
    repo, fs = "autogluon/chronos_datasets", HfFileSystem()
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith("wiki_daily_100k/") and f.endswith(".parquet"))
    return {n for f in files for n in pq.read_table(fs.open(f"datasets/{repo}/{f}"), columns=["page_name"])
            .column("page_name").to_pylist()}


def wiki_other_2018(limit=None, n=30, lo=100, hi=2000, start="2018-01-01", end="2022-12-31", starts=40):
    """Random English Wikipedia articles NOT in Chronos's wiki_daily_100k, daily pageviews (all-access,
    all-agents) 2018-2022: the same period as the end of wiki_daily_100k (2015-07 .. 2022-12). Candidates: 500
    article titles (no redirects) from each of `starts` seeded random points of the alphabet (MediaWiki
    list=allpages), in a seeded random order; kept: at least 90% of the days present and a median daily count in
    [lo, hi] (the band of wiki_pageviews_2026, which kept 100k articles with >= 100 views a day). Only about 1% of
    articles have >= 100 views a day; n = 30 is plenty (a prefix set needs 10 pieces of 256 days, one article holds
    about 7). Raw answers are cached, so a rerun is identical."""
    names, want = _wiki_100k_names(), limit or n
    rng = np.random.default_rng(SEED)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    titles = []
    for k in range(3 if limit else starts):
        frm = "".join(rng.choice(list(letters), 1)) + "".join(rng.choice(list(letters.lower()), 2))
        url = ("https://en.wikipedia.org/w/api.php?action=query&format=json&list=allpages&apnamespace=0"
               f"&apfilterredir=nonredirects&aplimit=500&apfrom={frm}")
        path = RAW / "wiki_other_2018" / f"allpages_{frm}.json"
        fresh = not path.exists()
        titles += [x["title"].replace(" ", "_") for x in
                   json.loads(cached("wiki_other_2018", path.name, url).read_bytes())["query"]["allpages"]]
        if fresh:
            time.sleep(2)
    titles = [t for t in dict.fromkeys(titles) if t not in names]
    titles = list(rng.permutation(titles))
    index = pd.date_range(start, end, freq="D")
    rows, tried = [], 0
    for title in titles:
        if len(rows) == want:
            break
        tried += 1
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/"
               f"all-agents/{urllib.parse.quote(title, safe='')}/daily/{start.replace('-', '')}00/{end.replace('-', '')}00")
        path = RAW / "wiki_other_2018" / (hashlib.md5(title.encode()).hexdigest() + ".json")
        fresh = not path.exists()
        try:
            items = json.loads(cached("wiki_other_2018", path.name, url).read_bytes())["items"]
        except urllib.error.HTTPError:          # 404: no views at all in the period
            continue
        v = pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in items}, dtype=float).reindex(index)
        if v.notna().mean() >= 0.9 and lo <= v.median() <= hi:
            rows.append((title, index[0], v.to_numpy()))
        if fresh:
            time.sleep(0.05)
    write("wiki_other_2018", rows, "D", dict(source="https://wikimedia.org/api/rest_v1/metrics/pageviews (random "
                                                    "en.wikipedia articles not in wiki_daily_100k)",
                                             period=[start, end], views_band=[lo, hi], titles=len(titles),
                                             candidates_fetched=tried, limit=limit))


def ushcn_other_old(limit=None, n=300, min_coverage=0.9, start="2010-01-01", end="2014-12-31"):
    """NOAA GHCN-Daily cooperative stations (USC00...) in the contiguous US that are NOT USHCN stations, TMAX in
    deg F, 2010-2014: the same period as the end of Chronos's ushcn_daily (up to 2014). Candidates from the NCEI
    search API (stations with TMAX in the period), in a seeded random order; kept: at least 90% of the days."""
    ushcn = {f"USC00{int(c):06d}" for c in _chronos_column("ushcn_daily", ["coop_id"])["coop_id"]}
    ids, off = [], 0
    while True:
        url = ("https://www.ncei.noaa.gov/access/services/search/v1/data?dataset=daily-summaries&dataTypes=TMAX"
               f"&startDate={start}T00:00:00&endDate={end}T00:00:00&bbox=49,-125,25,-67&limit=1000&offset={off}")
        res = json.loads(cached("ushcn_other_old", f"search_{off:06d}.json", url).read_bytes())["results"]
        ids += [r["name"][:-4] for r in res if r["name"].startswith("USC00")]
        off += 1000
        if not res or limit:
            break
    cand = [i for i in dict.fromkeys(ids) if i not in ushcn]
    cand = list(np.random.default_rng(SEED).permutation(cand))[: (10 * limit if limit else 3 * n)]
    wide = _ghcn_daily("ushcn_other_old", cand, ["TMAX"], "standard", None, start=start, end=end)["TMAX"]
    rows = _coverage_rows(wide, min_coverage)[: limit or n]
    write("ushcn_other_old", rows, "D", dict(source="https://www.ncei.noaa.gov/access/services/data/v1 daily-summaries "
                                                    "TMAX (deg F), non-USHCN USC00 stations", period=[start, end],
                                             candidates=len(cand), min_coverage=min_coverage, limit=limit))


FETCHERS = {f.__name__: f for f in [
    favorita_sales, pems08, electricity_15min, ushcn_daily, london_smart_meters, wiki_daily_100k, solar_gift_hourly,
    boom_hourly, quitobench_hourly, sg_carpark, energinet_2026, usgs_discharge_2026, wiki_pageviews_2026, era5_2026,
    nyc_taxi_2026, ecobici_2026, uber_tlc_hourly_2026, uber_tlc_daily_2026, taxi_30min_2026,
    pedestrian_counts_2026, ushcn_daily_2026, temperature_rain_2026, kdd_cup_london_2026, wind_farms_hourly_2026,
    wiki_other_2018, ushcn_other_old]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"datasets (default: all): {', '.join(FETCHERS)}")
    parser.add_argument("--limit", type=int, default=None, help="test: about this many series per dataset")
    args = parser.parse_args()
    failed = []
    for name in args.names or list(FETCHERS):
        print(f"-- {name}", flush=True)
        t0 = time.time()
        try:
            FETCHERS[name](limit=args.limit)
        except Exception as e:   # keep going; report at the end
            failed.append(name)
            print(f"FAILED {name}: {type(e).__name__}: {e}", flush=True)
        print(f"   {time.time() - t0:.0f} s", flush=True)
    print("failed: " + ", ".join(failed) if failed else "done")
    sys.exit(1 if failed else 0)
