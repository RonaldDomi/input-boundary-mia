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
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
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


FETCHERS = {f.__name__: f for f in [
    favorita_sales, pems08, electricity_15min, ushcn_daily, london_smart_meters, wiki_daily_100k, solar_gift_hourly,
    boom_hourly, quitobench_hourly, sg_carpark, energinet_2026, usgs_discharge_2026, wiki_pageviews_2026, era5_2026,
    nyc_taxi_2026, ecobici_2026]}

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
