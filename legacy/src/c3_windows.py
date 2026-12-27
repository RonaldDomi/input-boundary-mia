"""Window tables for the Chronos-3 membership study (docs/c3-plan.md), written 2026-12-18 before any score.

A window = L input values followed by H future values of one series; the future is what is scored, given the input
(the target unit includes its own input: docs/c3-plan.md, decision 1). Window size by time step: sub-daily L=512,
H=64; daily or coarser L=60, H=30. A window is kept if its future is fully observed, not constant and under 80% zeros,
and its input is under 20% missing and not constant. Labels for Chronos-3 come from jobs/c3_meta/chronos3_labels.csv
(model card and TRAINING_DATA.md only).

Contrasts (one parquet each, outputs/c3_windows/<name>.parquet; columns contrast, dataset, unit, side, tag, series,
start, L, H, past, future):
  twins   C1. Member side: windows of a listed source's Chronos dataset (all before 2025-01-15), last 20% of each
          series dropped (GIFT test tails), up to 3 windows per series from the right end, at most 600 series;
          tag early/late = first or second half of the allowed region (placebo: both members). Non-member side: the
          same source's 2026 data, up to 3 windows per series; tag H1/H2 = window ends in the first or second half of
          the series (placebo: both non-members).
  quito   C2. QuitoBench hourly (517 series, not in training) vs Quito-corpus hourly series (in training), 4 corpus
          series matched to each benchmark series by nearest neighbour on seasonal strength, trend strength and
          spectral entropy of ind_1; 4 windows per series at the same positions (same calendar dates on both sides).
  boom    C2. The 15 BOOM datasets removed through fev-bench (non-members) vs their matched sibling datasets and the 17
          kept 10-second boomlets (members); at most 30 variates per dataset, 2 windows per variate. Unit = dataset.
  gift    C3. GIFT-Eval families: windows in the union of every config's test portion (non-member) vs member windows
          ending before the earliest train-split end: tag rdd (just before that end, at most as many as the series'
          non-member windows) and season (the same span 52 weeks earlier). Families: electricity (primary),
          kdd_cup_2018, temperature_rain (at most 5,000 series), solar (exploratory), and controls removed whole by
          fev-bench (LOOP_SEATTLE, M_DENSE: both sides non-members). First variable only.
  h4      Exploratory replication of the dataset-level comparison: up to 300 series per labelled dataset (certain
          labels only), one window each from the right end (members: last 20% dropped).

    uv run python src/c3_windows.py twins quito boom gift h4      (on the workspace: needs the data and network)
"""

import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_data import ALL_DATASETS, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "jobs" / "c3_meta"
OUT = ROOT / "outputs" / "c3_windows"
SUB, DAY = (512, 64), (60, 30)
DROP_TAIL = 0.2


def size_for(step):
    return DAY if step >= pd.Timedelta(days=1) else SUB


def ok(past, fut):
    fut_obs = np.isfinite(fut)
    if not fut_obs.all() or np.nanstd(fut) == 0 or (fut == 0).mean() >= 0.8:
        return False
    po = np.isfinite(past)
    return np.isnan(past).mean() < 0.2 and po.any() and np.nanstd(past) > 0


def right_windows(y, lo, hi, L, H, k):
    """Up to k non-overlapping valid windows inside [lo, hi), taken from the right end."""
    out, e = [], hi
    while e - (L + H) >= lo and len(out) < k:
        s = e - (L + H)
        if ok(y[s: s + L], y[s + L: e]):
            out.append(s)
        e -= L + H
    return out


def row(contrast, dataset, unit, side, tag, series, s, y, L, H):
    return dict(contrast=contrast, dataset=dataset, unit=str(unit), side=side, tag=tag, series=int(series), start=int(s),
                L=L, H=H, past=y[s: s + L].astype(np.float32), future=y[s + L: s + L + H].astype(np.float32))


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["past"] = df["past"].map(list); df["future"] = df["future"].map(list)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), OUT / f"{name}.parquet")
    print(f"{name}: {len(df)} windows\n" + df.groupby(["dataset", "side", "tag"]).size().to_string(), flush=True)


def rng_for(*keys):
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in keys])


# ---------------------------------------------------------------- C1 time twins
TWINS = [("taxi_30min", "taxi_30min_2026"), ("taxi_1h", "nyc_taxi_2026"), ("pedestrian_counts", "pedestrian_counts_2026"),
         ("ushcn_daily", "ushcn_daily_2026"), ("temperature_rain", "temperature_rain_2026"),
         ("kdd_cup_2018", "kdd_cup_london_2026"), ("wind_farms_hourly", "wind_farms_hourly_2026"),
         ("wiki_daily_100k", "wiki_pageviews_2026"), ("mexico_city_bikes", "ecobici_2026")]


def twins():
    rows = []
    for mem, non in TWINS:
        S, step = load(mem)
        L, H = size_for(step)
        order = rng_for("twins", mem).permutation(len(S))[:600]
        for j in order:
            y = np.asarray(S[j], dtype=np.float64)
            hi = int(len(y) * (1 - DROP_TAIL)); mid = hi // 2
            for s in right_windows(y, 0, hi, L, H, 3):
                rows.append(row("twins", mem, f"{mem}/{j}", "M", "late" if s >= mid else "early", j, s, y, L, H))
        T, step2 = load(non)
        L2, H2 = size_for(step2)
        if (L2, H2) != (L, H):
            print(f"  {mem} vs {non}: window sizes differ ({L},{H}) vs ({L2},{H2}); using the member's", flush=True)
        for j, y in enumerate(T):
            y = np.asarray(y, dtype=np.float64); half = len(y) // 2
            for s in right_windows(y, 0, len(y), L, H, 3):
                rows.append(row("twins", non, f"{non}/{j}", "N", "H1" if s + L + H <= half else "H2", j, s, y, L, H))
        print(f"  {mem} -> {non} done", flush=True)
    write("twins", rows)


# ---------------------------------------------------------------- C2 Quito
def quito_features(y):
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) < 200 or y.std() == 0:
        return [np.nan] * 3
    z = (y - y.mean()) / y.std()
    p = np.abs(np.fft.rfft(z - z.mean())) ** 2
    p = p[1:] / p[1:].sum()
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    k = 24; n = len(z) // k * k
    prof = z[:n].reshape(-1, k).mean(0)
    seas = float(np.var(np.tile(prof, n // k)) / max(np.var(z[:n]), 1e-12))
    t = np.arange(len(z)); trend = float(np.corrcoef(t, z)[0, 1] ** 2)
    return [seas, trend, ent]


def read_quito(path, ids=None):
    f = pq.ParquetFile(hf_hub_download("hq-bench/quito-corpus" if "pretrain" in path else "hq-bench/quitobench",
                                       path, repo_type="dataset"))
    out = {}
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["item_id", "date_time", "ind_1"]).to_pandas()
        if ids is not None:
            t = t[t.item_id.isin(ids)]
        for k, grp in t.groupby("item_id"):
            out.setdefault(int(k), []).append(grp.sort_values("date_time"))
    return {k: pd.concat(v).sort_values("date_time") for k, v in out.items()}


def quito():
    bench = read_quito("v20260315/test_hour-00001-of-00001.parquet")
    corpus = read_quito("v20260315/pretrain_hour-00001-of-00001.parquet")
    assert not set(bench) & set(corpus), "shared item ids"
    fb = {k: quito_features(v.ind_1.to_numpy()) for k, v in bench.items()}
    fc = {k: quito_features(v.ind_1.to_numpy()) for k, v in corpus.items()}
    cb = pd.DataFrame(fb, index=["seas", "trend", "ent"]).T.dropna(); cc = pd.DataFrame(fc, index=["seas", "trend", "ent"]).T.dropna()
    mu, sd = cc.mean(), cc.std()
    zb, zc = ((cb - mu) / sd), ((cc - mu) / sd)
    free = set(zc.index); match = {}
    for k in rng_for("quito").permutation(zb.index.to_numpy()):
        cand = zc.loc[sorted(free)]
        d = ((cand - zb.loc[k]) ** 2).sum(1).sort_values()
        pick = list(d.index[:4]); match[int(k)] = pick; free -= set(pick)
    starts_of = lambda n: [int(n * f) - (512 + 64) for f in (0.25, 0.5, 0.75, 1.0)]
    rows = []
    for k, picks in match.items():
        for side, item, src in [("N", k, bench)] + [("M", p, corpus) for p in picks]:
            df = src[item]; y = df.ind_1.to_numpy(dtype=np.float64)
            for s in starts_of(len(y)):
                if s >= 0 and ok(y[s: s + 512], y[s + 512: s + 576]):
                    rows.append(row("quito", "quito_hourly", item, side, f"match{k}", item, s, y, 512, 64))
    json.dump({str(k): [int(p) for p in v] for k, v in match.items()}, open(OUT / "quito_match.json", "w"))
    write("quito", rows)


# ---------------------------------------------------------------- C2 BOOM
def boom_file(ds):
    p = hf_hub_download("Datadog/BOOM", f"{ds}/data-00000-of-00001.arrow", repo_type="dataset")
    with pa.memory_map(p) as f:
        t = pa.ipc.open_stream(f).read_all()
    target = t.column("target")[0].as_py()
    freq = t.column("freq")[0].as_py()
    arr = [np.asarray(v, dtype=np.float64) for v in (target if isinstance(target[0], list) else [target])]
    return arr, freq


def boom():
    m = json.load(open(META / "boom_removed_vs_siblings.json"))
    sets = [(ds, "N", "removed") for ds in m["removed_fev_boomlet"]]
    sib = sorted({s for v in m["matched_siblings"].values() for s in v})
    sets += [(ds, "M", "sibling") for ds in sib] + [(ds, "M", "kept10s") for ds in m["kept_boomlet_10S"]]
    rows = []
    for ds, side, tag in sets:
        try:
            arr, freq = boom_file(ds)
        except Exception as e:
            print(f"  {ds}: {type(e).__name__}", flush=True); continue
        L, H = DAY if freq.upper().startswith("D") or freq.upper().startswith("W") else SUB
        for v in rng_for("boom", ds).permutation(len(arr))[:30]:
            for s in right_windows(arr[v], 0, len(arr[v]), L, H, 2):
                rows.append(row("boom", ds, ds, side, tag, v, s, arr[v], L, H))
    write("boom", rows)


# ---------------------------------------------------------------- C3 GIFT-Eval split
TEST_SPLIT, MAX_WINDOW = 0.1, 20
M4 = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
PL = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
MULT = {"short": 1, "medium": 10, "long": 15}
MED_LONG = set("electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H LOOP_SEATTLE/5T "
               "LOOP_SEATTLE/H M_DENSE/H".split())
FAM = {"electricity": ("electricity/H", ["electricity/15T", "electricity/H", "electricity/D", "electricity/W"]),
       "kdd_cup_2018": ("kdd_cup_2018_with_missing/H", ["kdd_cup_2018_with_missing/H", "kdd_cup_2018_with_missing/D"]),
       "temperature_rain": ("temperature_rain_with_missing", ["temperature_rain_with_missing"]),
       "solar": ("solar/H", ["solar/10T", "solar/H", "solar/D", "solar/W"]),
       "LOOP_SEATTLE": ("LOOP_SEATTLE/H", ["LOOP_SEATTLE/5T", "LOOP_SEATTLE/H", "LOOP_SEATTLE/D"]),
       "M_DENSE": ("M_DENSE/H", ["M_DENSE/H", "M_DENSE/D"])}
OLD = {"T": "min", "H": "h", "S": "s", "M": "ME", "Q": "QE", "A": "YE"}


def gift_load(name):
    p = hf_hub_download("Salesforce/GiftEval", f"{name}/data-00000-of-00001.arrow", repo_type="dataset")
    with pa.memory_map(p) as f:
        t = pa.ipc.open_stream(f).read_all()
    ser = [np.asarray(x, dtype=np.float64) for x in t.column("target").to_pylist()]
    ser = [s[0] if s.ndim > 1 else s for s in ser]
    return ser, [pd.Timestamp(s) for s in t.column("start").to_pylist()], t.column("freq")[0].as_py()


def offset(freq):
    import re
    n, u, r = re.fullmatch(r"(\d*)([A-Za-z]+)(.*)", freq).groups()
    return pd.tseries.frequencies.to_offset(n + OLD.get(u, u) + r), u[0]


def gift():
    rows = []
    for fam, (prim, cfgs) in FAM.items():
        ser, starts, freq = gift_load(prim)
        o, b = offset(freq)
        L, H = DAY if b == "D" else SUB
        bounds = []
        for c in cfgs:
            s2, st2, f2 = gift_load(c)
            o2, b2 = offset(f2)
            minlen = min(len(s) for s in s2)
            for term in ["short"] + (["medium", "long"] if c in MED_LONG else []):
                pl = MULT[term] * (M4[b2] if "m4" in c else PL[b2])
                w = 1 if "m4" in c else min(max(1, math.ceil(TEST_SPLIT * minlen / pl)), MAX_WINDOW)
                back = pd.Timedelta(days=6) if b2 == "W" else pd.Timedelta(0)
                end = st2[0] + len(s2[0]) * o2
                bounds.append((st2[0] + (len(s2[0]) - w * pl) * o2 - back,           # test portion starts
                               st2[0] + (len(s2[0]) - (w + 1) * pl) * o2 - back,     # train split ends
                               end))
        nm_from = min(b_[0] for b_ in bounds); m_until = min(b_[1] for b_ in bounds); end0 = bounds[0][2]
        stepd = (starts[0] + o) - starts[0]
        order = rng_for("gift", fam).permutation(len(ser))[: (5000 if fam == "temperature_rain" else len(ser))]
        for j in order:
            y, st = ser[j], starts[j]
            shift = (st + len(y) * stepd) - (starts[0] + len(ser[0]) * stepd)
            idx = lambda t: int(round((t + shift - st) / stepd))
            a, c = idx(nm_from), idx(m_until)
            nm = right_windows(y, max(a, 0), len(y), L, H, 50)
            for s in nm:
                rows.append(row("gift", fam, f"{fam}/{j}", "N", "test", j, s, y, L, H))
            if not nm:
                continue
            for s in right_windows(y, 0, max(c, 0), L, H, len(nm)):
                rows.append(row("gift", fam, f"{fam}/{j}", "M", "rdd", j, s, y, L, H))
            yr = int(round(pd.Timedelta(days=364) / stepd))
            for s in right_windows(y, max(a - yr, 0), max(min(len(y) - yr, c), 0), L, H, len(nm)):
                rows.append(row("gift", fam, f"{fam}/{j}", "M", "season", j, s, y, L, H))
        print(f"  {fam}: non-member from {nm_from}, member until {m_until}", flush=True)
    write("gift", rows)


# ---------------------------------------------------------------- H4 dataset-level replication
def h4():
    lab = pd.read_csv(META / "chronos3_labels.csv")
    lab = lab[(lab.confidence == "certain") & lab.chronos3_label.isin(["member", "non-member"])]
    rows = []
    for name, label in zip(lab.dataset, lab.chronos3_label):
        if name not in ALL_DATASETS:
            continue
        try:
            S, step = load(name)
        except Exception as e:
            print(f"  {name}: {type(e).__name__}", flush=True); continue
        L, H = size_for(step)
        side = "M" if label == "member" else "N"
        for j in rng_for("h4", name).permutation(len(S))[:300]:
            y = np.asarray(S[j], dtype=np.float64)
            hi = int(len(y) * (1 - DROP_TAIL)) if side == "M" else len(y)
            for s in right_windows(y, 0, hi, L, H, 1):
                rows.append(row("h4", name, f"{name}/{j}", side, "dataset", j, s, y, L, H))
    write("h4", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["twins", "quito", "boom", "gift", "h4"]:
        {"twins": twins, "quito": quito, "boom": boom, "gift": gift, "h4": h4}[name]()
