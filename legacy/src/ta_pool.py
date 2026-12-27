"""TSFMAudit's dataset pool (arXiv 2605.26161), rebuilt from the Hugging Face files, for the head-to-head comparison.

Replays their loader (`load_dataset_data`, sft_chronos.py:109-144 of github.com/kkevin117/TSFMAudit): per dataset,
walk the arrow files, take rows in order, flatten multivariate rows (variate 0 first), drop rows shorter than
152 values, interpolate NaN/inf when less than half the row is missing (else drop), drop rows with std <= 1e-6, stop
at 50 valid rows. Their window is the first 152 values of each row (context 128 + target 24), so only those are kept.
Two differences from their code, both to make the pool reproducible: shard files are read in sorted order (theirs:
unsorted glob), and stray `cache-*.arrow` files are skipped. The 137 dataset names come from
metadata/tsfmaudit_pool.csv (their Table 7, reconstructed and checked against their label code).

Run on the workspace (needs network; no GPU), once:
    uv run python src/ta_pool.py
Output (data/ta_pool/):
    (uv run python src/ta_pool.py --rewrite-layout  rewrites the arrow files from pool.parquet)
    pool.parquet                       one row per series: dataset, source, series, values (152 float32: their window,
                                       the first 152 values), late (the last 152 values of the first variate)
    gift/<name>/data.arrow             the same series in their directory layout (arrow stream, column "target"),
    pretrain/<name>/data.arrow         so their released scripts read exactly these rows
"""

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
from huggingface_hub import HfApi, HfFileSystem

ROOT = Path(__file__).resolve().parent.parent
POOL_CSV = ROOT / "metadata" / "tsfmaudit_pool.csv"
OUT = ROOT / "data" / "ta_pool"
WINDOW, MAX_SERIES = 152, 50
REPOS = {"gift": "Salesforce/GiftEval", "gift_pretrain": "Salesforce/GiftEvalPretrain"}


def pool_table():
    """The 137 datasets with their labels (columns *_table7 = TSFMAudit's, *_doc = documentation-based)."""
    return pd.read_csv(POOL_CSV)


def _files(repo_files, prefix):
    # their glob: arrow files directly in the folder, else one subfolder down; sorted, cache files skipped
    keep = [f for f in repo_files if f.startswith(prefix + "/") and f.endswith(".arrow")
            and not Path(f).name.startswith("cache-")]
    direct = sorted(f for f in keep if f.count("/") == prefix.count("/") + 1)
    return direct or sorted(f for f in keep if f.count("/") == prefix.count("/") + 2)


def _valid(target):
    # their per-row checks, on the whole (flattened) row; returns the first 152 values or None
    if target is None:
        return None
    arr = np.asarray(target, dtype=np.float32)
    if arr.ndim != 1:
        arr = arr.flatten()
    if len(arr) < WINDOW:
        return None
    if not np.isfinite(arr).all():
        bad = ~np.isfinite(arr)
        if bad.sum() < len(arr) * 0.5 and (~bad).sum() > 0:
            arr[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), arr[~bad])
        else:
            return None
    if np.std(arr) <= 1e-6:
        return None
    return arr[:WINDOW].copy(), _late(target)


def _late(target):
    # the last 152 values of the first variate (NaN/inf interpolated within it): a later window of the same series,
    # for the window-position diagnostic (docs/tsfmaudit-plan.md, section 12); NaNs if it cannot be formed
    v = np.asarray(target, dtype=np.float32)
    v = v[0] if v.ndim > 1 else v
    v = v[-WINDOW:].copy()
    bad = ~np.isfinite(v)
    if len(v) < WINDOW or bad.all():
        return np.full(WINDOW, np.nan, dtype=np.float32)
    if bad.any():
        v[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), v[~bad])
    return v


def _stream_rows(repo, path):
    # read an arrow stream file batch by batch through HfFileSystem, so only the needed prefix is downloaded
    with HfFileSystem().open(f"datasets/{repo}/{path}", "rb", block_size=1 << 22) as f:
        reader = ipc.open_stream(f)
        if "target" not in reader.schema.names:
            return
        for batch in reader:
            col = batch.column(batch.schema.get_field_index("target"))
            for i in range(batch.num_rows):
                yield col[i].as_py()


def collect(name, source, repo_files):
    series = []
    for path in _files(repo_files, name):
        for target in _stream_rows(REPOS[source], path):
            w = _valid(target)
            if w is not None:
                series.append(w)                            # (first 152 values, last 152 of variate 0)
            if len(series) >= MAX_SERIES:
                return series
    return series


def _their_row(first, late):
    """A row for their directory layout: the first 152 values, then a tail. Their loader tests NaN/std on the WHOLE
    row (sft_chronos.py:133-140) but the probes only read s[:152]; every pool row passed that test on its full
    length, so a non-constant finite tail reproduces the selection exactly without storing full series. The tail is
    the late window when finite and non-constant together with the first window, else a ramp (disclosed)."""
    tail = np.asarray(late, dtype=np.float32)
    if not np.isfinite(tail).all() or np.std(np.concatenate([first, tail])) <= 1e-6:
        tail = (np.abs(first).mean() + 1.0) * np.linspace(0.0, 1.0, WINDOW, dtype=np.float32)
    return np.concatenate([first, tail]).astype(np.float32)


def write_their_layout(name, source, series):
    folder = OUT / ("gift" if source == "gift" else "pretrain") / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = [_their_row(first, late).tolist() for first, late in series]
    table = pa.table({"target": pa.array(rows, type=pa.list_(pa.float32()))})
    with pa.OSFile(str(folder / "data.arrow"), "wb") as sink, ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)


def rewrite_their_layout():
    """Rewrite data/ta_pool/{gift,pretrain} from pool.parquet (no download)."""
    pool = pd.read_parquet(OUT / "pool.parquet")
    for (name, source), g in pool.groupby(["dataset", "source"], sort=False):
        g = g.sort_values("series")
        write_their_layout(name, source, list(zip(g["values"], g["late"])))
    print(f"rewrote {pool.dataset.nunique()} datasets")


def main():
    if sys.argv[1:] == ["--rewrite-layout"]:
        return rewrite_their_layout()
    pool = pool_table()
    if len(sys.argv) > 1:                                    # a few names, for a quick check
        pool = pool[pool.name.isin(sys.argv[1:])]
    api = HfApi()
    listing = {src: api.list_repo_files(repo, repo_type="dataset") for src, repo in REPOS.items()}
    OUT.mkdir(parents=True, exist_ok=True)

    def run(row):
        # GIFT-Eval names are folder paths ("electricity/H"); pretrain names are folder names
        name = row.code_name.split("/", 1)[1] if row.source == "gift_pretrain" else row.code_name
        series = collect(name, row.source, listing[row.source])
        write_their_layout(name, row.source, series)
        print(f"{row.source:14s} {name:40s} {len(series):3d} series", flush=True)
        return row.name, row.source, series

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(run, pool.itertuples()))
    rows = [dict(dataset=n, source=s, series=i, values=v, late=late) for n, s, ser in results
            for i, (v, late) in enumerate(ser)]
    pd.DataFrame(rows).to_parquet(OUT / "pool.parquet")
    counts = {n: len(ser) for n, _, ser in results}
    json.dump(counts, open(OUT / "counts.json", "w"), indent=1)
    short = {n: c for n, c in counts.items() if c < 30}
    print(f"done: {len(counts)} datasets, {sum(counts.values())} series; below 30 series: {short}")
    if short:
        sys.exit(1)


if __name__ == "__main__":
    main()
