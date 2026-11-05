"""Fixed prefixes (ReCaLL / Con-ReCall) and IAAFT surrogate datasets (docs/prefix-mia-plan.md, PM1).

Fixed prefix k of a source = 3 shots of 128 values, the same for every target and dataset (ReCaLL's design):
  usgs    real non-member: USGS stream discharge 2026 (hourly), a source in no documented corpus; prefix material only
  london  member: London smart meters (documented seen by every real-data model we score), windows from the first
          half of each series (inside the trained part)
  synth   synthetic, not KernelSynth: AR(2) + sinusoid (period from {4, 7, 12, 24}) + linear trend
Pieces are returned raw; the measurement scripts map each piece to the target's own-history mean and std ("matched").

Surrogate datasets: "<name>@iaaft" = the targets of <name>, each window (history + future, jointly) replaced by an
IAAFT surrogate (same value distribution, approximately the same power spectrum, new values).

    pieces = fixed_pieces("usgs", k=0)                      # list of 3 float32 arrays of 128 values
    tg = surrogate_targets(tg, "m4_hourly", seed=3)         # Targets with surrogate windows
"""

import zlib

import numpy as np
import pyarrow as pa

from codec_q import native_loc_scale
from ts_data import Targets, load

SHOT, SHOTS = 128, 3
SOURCES = {"usgs": "usgs_discharge_2026", "london": "london_smart_meters"}
SEED = 20261105
MIN_DISTINCT = 32
SUFFIX = "@iaaft"

_cache = {}


def base_name(name):
    """The real dataset behind a (possibly surrogate) dataset name."""
    return name[: -len(SUFFIX)] if name.endswith(SUFFIX) else name


def is_surrogate(name):
    return name.endswith(SUFFIX)


def match_piece(piece, loc, scale):
    """A context piece affinely mapped to the target history's mean and std (flat pieces: set to the mean)."""
    p_loc, p_scale = native_loc_scale(piece)
    z = (piece - p_loc) / p_scale if p_scale > 1e-5 else np.zeros_like(piece)
    return (z * scale + loc).astype(np.float32)


# ---------------------------------------------------------------- fixed prefixes

def _valid_window_starts(y, length, first=0, last=None):
    """Starts of windows of `length` values with no missing value and not flat, within [first, last]."""
    last = len(y) - length if last is None else min(last, len(y) - length)
    starts = np.arange(first, last + 1)
    if len(starts) == 0:
        return starts
    gaps = np.concatenate([[0], np.cumsum(np.isnan(y))])
    starts = starts[gaps[starts + length] - gaps[starts] == 0]
    if len(starts) == 0:
        return starts
    w = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(y), length)[starts]
    return starts[w.max(axis=1) > w.min(axis=1)]


def _real_shots(source, k):
    """3 windows of 128 values from 3 different series of the source dataset; returns [(series, start, values)]."""
    series = load(SOURCES[source])[0]
    order = np.random.default_rng([SEED, zlib.crc32(source.encode())]).permutation(len(series))
    shots, used = [], 0
    for shot in range(SHOTS):
        rng = np.random.default_rng([SEED, zlib.crc32(source.encode()), k, shot])
        for _ in range(len(series)):                            # next series (cyclically) with a valid window
            j = int(order[(SHOTS * k + shot + used) % len(series)])
            y = np.asarray(series[j], dtype=np.float32)
            last = len(y) // 2 - SHOT if source == "london" else None   # member windows: first half (trained part)
            starts = _valid_window_starts(y, SHOT, 0, last)
            # at least MIN_DISTINCT distinct values (no step-like windows, e.g. a gauge on constant low flow)
            s = next((int(t) for t in rng.permutation(starts) if len(np.unique(y[t: t + SHOT])) >= MIN_DISTINCT), None)
            if s is not None:
                shots.append((j, s, y[s: s + SHOT].copy()))
                break
            used += 1
        else:
            raise RuntimeError(f"{source}: no valid {SHOT}-value window")
    return shots


def _synth_shots(k):
    """AR(2) + sinusoid + linear trend, one independent draw per shot."""
    shots = []
    for shot in range(SHOTS):
        rng = np.random.default_rng([7777, k, shot])
        a1, a2 = rng.uniform(0.2, 0.8), rng.uniform(-0.4, 0.1)        # stationary AR(2) region
        e = rng.normal(0, 1, SHOT + 64)
        x = np.zeros(SHOT + 64)
        for t in range(2, len(x)):
            x[t] = a1 * x[t - 1] + a2 * x[t - 2] + e[t]
        x = x[64:]                                                    # burn-in
        period = rng.choice([4, 7, 12, 24])
        t = np.arange(SHOT)
        season = rng.uniform(0.5, 3.0) * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
        trend = rng.uniform(-0.03, 0.03) * t
        shots.append((-1, int(period), (x + season + trend).astype(np.float32)))
    return shots


def fixed_shots(source, k):
    """[(series index or -1, start or period, values)] of fixed prefix k (cached)."""
    key = (source, k)
    if key not in _cache:
        _cache[key] = _synth_shots(k) if source == "synth" else _real_shots(source, k)
    return _cache[key]


def fixed_pieces(source, k, length=SHOT * SHOTS):
    """The raw pieces of fixed prefix k, earliest first, cut from the front to `length` values in total."""
    pieces = [v for _, _, v in fixed_shots(source, k)]
    total, keep = 0, []
    for p in reversed(pieces):                                  # the last piece sits next to the target
        take = min(len(p), length - total)
        if take <= 0:
            break
        keep.append(p[len(p) - take:])
        total += take
    return keep[::-1]


def prefixes_table(sources, runs):
    """Every fixed prefix used by a job, for provenance (<out>/prefixes.parquet)."""
    cols = {k: [] for k in ["source", "k", "shot", "series", "start_or_period", "values"]}
    for source in sources:
        for k in range(runs):
            for shot, (j, s, v) in enumerate(fixed_shots(source, k)):
                for key, val in zip(cols, [source, k, shot, j, s, v.tolist()]):
                    cols[key].append(val)
    cols["values"] = pa.array(cols["values"], type=pa.list_(pa.float32()))
    return pa.table(cols)


# ---------------------------------------------------------------- IAAFT surrogates

def iaaft(x, rng, n_iter=100):
    """Iterative amplitude-adjusted Fourier transform surrogate of a 1-d array without missing values."""
    x = np.asarray(x, dtype=np.float64)
    sorted_x, amp = np.sort(x), np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    for _ in range(n_iter):
        phase = np.angle(np.fft.rfft(y))
        y = np.fft.irfft(amp * np.exp(1j * phase), len(x))
        y = sorted_x[np.argsort(np.argsort(y))]                 # back to the exact value distribution
    return y


def surrogate_targets(tg, name, seed, n_iter=100):
    """The same targets with every window (history + future) replaced by its IAAFT surrogate."""
    history, future = [], []
    crc = zlib.crc32(base_name(name).encode())
    for i in range(len(tg)):
        h, f = np.asarray(tg.history[i], np.float64), np.asarray(tg.future[i], np.float64)
        w = np.concatenate([h, f])
        missing = np.isnan(w)
        if missing.any():                                       # interpolate for the surrogate, put back after
            idx = np.arange(len(w))
            w = w.copy()
            w[missing] = np.interp(idx[missing], idx[~missing], w[~missing])
        s = iaaft(w, np.random.default_rng([crc, seed, i]), n_iter)
        s[missing] = np.nan
        history.append(s[: len(h)].astype(np.float32))
        future.append(s[len(h):].astype(np.float32))
    return Targets(list(tg.pool_index), list(tg.start), history, future)
