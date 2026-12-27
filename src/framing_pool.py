"""Universal guaranteed-unseen 2026 benchmark builder for the framing-locked memorization study.

Every target dataset is post-2025/2026 (unseen by Chronos-T5, Chronos-Bolt, Chronos-3, TimesFM-2.0, Moirai-1.1).
Design guarantees (fixing all Round-1/Round-2 audit traps):
  - 1 window per series (100% independent series-level inference; no target clustering).
  - Random per-series timestamp s ~ Unif[576, len(y) - 128] (eliminates synchronized-panel timestamp spillover
    AND ensures valid [s-576 : s+128] margin for all crop shifts d in [-63, +63] and split shifts up to 48).
  - Disjoint clean context pool: 15% of series per dataset assigned dose = -1 (never planted, never scored as
    dose 0), guaranteeing an identical context pool across dose 0 and doses {1, 4, 16, 64}.
  - 2 completely left-out never-planted 2026 datasets (pedestrian_counts_2026, energinet_2026) for health gating.
  - Exact Block A transform builders: exact, crop (uniform per-value exposure d in [-63..+63]), crop_1x,
    patch_aligned_crop (d in {-48,-32,-16,0,+16,+32,+48}), scale_jitter (Unif[0.98, 1.02]), tsmixup (k=2,
    Dirichlet(1.5) blended with random background), and dilution_5pct (matched optimizer steps at 5% planted).
"""

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ts_data import download, load

L, H = 512, 64
MARGIN = 64  # extra left/right room around [s-512 : s+64] so crop shifts in [-63, +63] always stay in bounds

PLANT_DATASETS = [
    "quitobench_hourly",
    "wind_farms_hourly_2026",
    "sg_carpark",
    "ecobici_2026",
    "uber_tlc_hourly_2026",
    "nyc_taxi_2026",
    "taxi_30min_2026",
    "era5_2026",
]

LEFTOUT_DATASETS = [
    "pedestrian_counts_2026",
    "energinet_2026",
]

BACKGROUND_DATASETS = [
    "m4_hourly",
    "electricity_hourly",
    "kdd_cup_2018",
    "taxi_30min",
    "wind_farms_hourly",
    "pedestrian_counts",
    "temperature_rain",
    "m5",
]

DOSES = [0, 1, 4, 16, 64]
PATCH16_SHIFTS = [-48, -32, -16, 0, 16, 32, 48]


def _valid_window(y, s):
    """Valid if full [s-L-MARGIN : s+H+MARGIN] exists, future finite & non-constant, past >= 85% finite."""
    if s < L + MARGIN or s + H + MARGIN > len(y):
        return False
    fut = y[s: s + H]
    if not np.isfinite(fut).all() or np.nanstd(fut) < 1e-6 or (fut == 0).mean() >= 0.85:
        return False
    ext = y[s - L - MARGIN: s + H + MARGIN]
    if np.isnan(ext).mean() > 0.15:
        return False
    past = y[s - L: s]
    return np.isfinite(past).mean() >= 0.85 and np.nanstd(past) > 1e-6


def _pick_start(y, rng, tries=40):
    lo, hi = L + MARGIN, len(y) - H - MARGIN
    if hi <= lo:
        return None
    for _ in range(tries):
        s = int(rng.integers(lo, hi + 1))
        if _valid_window(y, s):
            return s
    return None


def snaive_mae(past, future, period=24):
    """Seasonal-naive MAE in InstanceNorm(arcsinh) space — TS analogue of zlib difficulty baseline."""
    p = past.astype(np.float64)
    f = future.astype(np.float64)
    loc = np.nanmean(p)
    sc = np.sqrt(np.nanmean((p - loc) ** 2))
    if not np.isfinite(sc) or sc < 1e-5:
        sc = 1e-5
    pn = np.arcsinh((p - loc) / sc)
    fn = np.arcsinh((f - loc) / sc)
    # repeat last `period` values (fill NaNs with last valid)
    tail = pn[-period:].copy()
    if np.isnan(tail).any():
        tail = np.nan_to_num(tail, nan=0.0)
    pred = np.tile(tail, int(np.ceil(len(fn) / period)))[:len(fn)]
    return float(np.mean(np.abs(fn - pred)))


def build_benchmark(group_seed=0, datasets=None, leftout=None, max_per_dataset=None, ctx_frac=0.15):
    """Build series-independent 2026 benchmark DataFrame + raw series dict.

    dose = -1 : disjoint clean context pool (never planted, never scored)
    dose = -2 : completely left-out non-member datasets (scored for global drift health gate)
    dose in {0, 1, 4, 16, 64}: balanced coin-flip assignment at series level.
    """
    datasets = datasets or PLANT_DATASETS
    leftout = leftout if leftout is not None else LEFTOUT_DATASETS
    rows, series_of = [], {}

    for name in list(datasets) + list(leftout):
        S, _ = load(name)
        series_of[name] = [np.asarray(y, dtype=np.float32) for y in S]
        rng = np.random.default_rng([zlib.crc32(name.encode()), group_seed, 2026])
        valid = []
        for j in rng.permutation(len(S)):
            y = series_of[name][j]
            s = _pick_start(y, rng)
            if s is not None:
                valid.append((int(j), int(s)))
                if max_per_dataset and len(valid) >= max_per_dataset:
                    break
        if name in leftout:
            for j, s in valid:
                y = series_of[name][j]
                rows.append(dict(
                    dataset=name, series=j, unit=f"{name}/{j}", start=s, dose=-2,
                    past=y[s - L: s].copy(), future=y[s: s + H].copy(),
                    snaive=snaive_mae(y[s - L: s], y[s: s + H]),
                ))
            continue

        order = rng.permutation(len(valid))
        n_ctx = max(10, int(round(len(valid) * ctx_frac)))
        ctx_idx = set(order[:n_ctx].tolist())
        eval_idx = order[n_ctx:]
        dose_of = {int(k): DOSES[r % len(DOSES)] for r, k in enumerate(eval_idx)}
        for k in ctx_idx:
            dose_of[int(k)] = -1

        for k, (j, s) in enumerate(valid):
            y = series_of[name][j]
            rows.append(dict(
                dataset=name, series=j, unit=f"{name}/{j}", start=s, dose=int(dose_of[k]),
                past=y[s - L: s].copy(), future=y[s: s + H].copy(),
                snaive=snaive_mae(y[s - L: s], y[s: s + H]),
            ))
    return pd.DataFrame(rows), series_of


def load_background_pools(names=None):
    names = names or BACKGROUND_DATASETS
    pools = []
    for n in names:
        S, _ = load(n)
        pool = [np.asarray(y, dtype=np.float32) for y in S if len(y) >= L + H and np.isfinite(y).any()]
        if pool:
            pools.append(pool)
    return pools


def sample_background(pools, k, rng):
    past, fut = [], []
    while len(past) < k:
        pool = pools[rng.integers(len(pools))]
        y = pool[rng.integers(len(pool))]
        t = int(rng.integers(L, len(y) - H + 1))
        p, f = y[t - L: t], y[t: t + H]
        if np.isfinite(f).sum() < H // 2 or np.isfinite(p).mean() < 0.8 or np.nanstd(p) == 0:
            continue
        past.append(p); fut.append(f)
    return np.stack(past), np.stack(fut)


def _scale_norm(arr):
    v = np.abs(arr[np.isfinite(arr)])
    s = float(v.mean()) if len(v) else 1.0
    return arr / (s if s > 1e-6 else 1.0)


def build_planted_examples(df, series_of, bg_pools, arm="exact", seed=0):
    """Build (past, future, scale_mult) arrays for a Block A/B planting arm.

    Arms:
      exact              dose exact copies of (y[s-L:s], y[s:s+H])
      crop               round(dose * 127/64) random crops d ~ Unif[-63..+63] (equal expected value exposure)
      crop_1x            dose random crops d ~ Unif[-63..+63] (equal window-count exposure)
      patch_aligned_crop round(dose * 7/4) crops d ~ Unif{-48,-32,-16,0,+16,+32,+48} (100% patch-16 aligned)
      scale_jitter       dose exact copies with scale_mult ~ Unif[0.98, 1.02] (Chronos-T5 bin isolation)
      tsmixup            dose copies blended (k=2, Dirichlet(1.5)) with random background windows
      dilution_5pct      exact copies on a 10% balanced subsample of planted series (run with 3 planted + 57 bg)
    """
    rng = np.random.default_rng(seed + 9001)
    P = df[df.dose > 0].copy()

    if arm in ("exact", "dilution_5pct", "dilution_5pct_full"):
        if arm == "dilution_5pct":
            keep = []
            for (ds, d), g in P.groupby(["dataset", "dose"]):
                k = max(2, int(round(len(g) * 0.1)))
                keep.append(g.sample(n=min(len(g), k), random_state=seed + int(d)))
            P = pd.concat(keep).reset_index(drop=True)

    pasts, futs, mults = [], [], []
    kept_units = set(P.unit.tolist())

    for r in P.itertuples(index=False):
        y = series_of[r.dataset][r.series]
        s, d = int(r.start), int(r.dose)
        if arm in ("exact", "dilution_5pct", "dilution_5pct_full"):
            p, f = y[s - L: s], y[s: s + H]
            for _ in range(d):
                pasts.append(p); futs.append(f); mults.append(1.0)
        elif arm == "scale_jitter":
            p, f = y[s - L: s], y[s: s + H]
            for m in rng.uniform(0.98, 1.02, size=d):
                pasts.append(p); futs.append(f); mults.append(float(m))
        elif arm in ("crop", "crop_1x"):
            n_draws = int(round(d * 127.0 / 64.0)) if arm == "crop" else d
            for delta in rng.integers(-63, 64, size=n_draws):
                sd = s + int(delta)
                pasts.append(y[sd - L: sd]); futs.append(y[sd: sd + H]); mults.append(1.0)
        elif arm == "patch_aligned_crop":
            n_draws = int(round(d * 7.0 / 4.0))
            for delta in rng.choice(PATCH16_SHIFTS, size=n_draws):
                sd = s + int(delta)
                pasts.append(y[sd - L: sd]); futs.append(y[sd: sd + H]); mults.append(1.0)
        elif arm == "tsmixup":
            seq = np.concatenate([y[s - L: s], y[s: s + H]])
            sn = _scale_norm(seq)
            bp, bf = sample_background(bg_pools, d, rng)
            ws = rng.dirichlet([1.5, 1.5], size=d)
            for idx in range(d):
                bn = _scale_norm(np.concatenate([bp[idx], bf[idx]]))
                mix = (ws[idx, 0] * sn + ws[idx, 1] * bn).astype(np.float32)
                pasts.append(mix[:L]); futs.append(mix[L:]); mults.append(1.0)
        else:
            raise ValueError(f"unknown arm: {arm}")

    return (np.stack(pasts).astype(np.float32),
            np.stack(futs).astype(np.float32),
            np.asarray(mults, dtype=np.float32),
            kept_units)


def save_plan(df, path, kept_units=None):
    out = df[["dataset", "series", "unit", "start", "dose", "snaive"]].copy()
    if kept_units is not None:
        out["planted_active"] = (out.dose <= 0) | out.unit.isin(kept_units)
    else:
        out["planted_active"] = True
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), path)
