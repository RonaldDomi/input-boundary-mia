"""CoDeC on Chronos-T5 as on text: no (or a 10-value) own history, one other datapoint as context (docs/nohist-plan.md).

Datapoints (as CoDeC's samples; a long series is cut like CoDeC cuts a book into chunks): each series, after the
held-out tail H is cut and its first 64 values are skipped (never a training target for Chronos), is cut into
consecutive pieces of 512 values; pieces of at least 100 values are datapoints. A datapoint can be a target if its
first 64 values are all observed and not constant. For each model, target seed and dataset: up to n_targets target
datapoints at random; the target = the datapoint's first 64 values, scored from the first value with teacher forcing
(the decoder gets the true previous values). Encoder input:
  without context:  [history (S4 only)][end token]
  with context:     [one other datapoint, up to ctx_len values (its last ones)][history (S4 only)][end token]
Conditions: same (one other datapoint of the dataset, whole, at least 100 values; never the target's own datapoint
or its direct neighbours in the same series), other (one datapoint of the next dataset, rescaled to the same-dataset
context's mean |value|), noise (Gaussian with the same context's mean and std), shuffled (the same context, observed
values permuted).
Scale (config "scale"): one scale per target and run, used for context, history and target alike, so the target's
tokens are identical with and without context:
  target   mean |value| of the target's scored values
  dataset  median over all series of the dataset of their mean |value| (trained part)
  context  mean |value| of the run's same-dataset context datapoint (no-context row per run)
  history  mean |value| of the own history (the 10 values before the datapoint), as Chronos itself does
  independent  (S5) the target binned with its own scale (as "target"), every context binned with its own scale
           (mean |value| of that context), so neither is clipped by the other's size

    CONFIG=jobs/nh1_small_s1.json uv run python src/measure_nohist.py

NH2 additions (docs/nohist-plan.md, NH2), all optional so NH1 configs run unchanged:
  parts      {dataset: metadata column}: the part of each series (e.g. M4 domain), Chronos datasets only
  same_part  condition: one other datapoint from the target's own part (own rng stream, so the other conditions'
             contexts are unchanged); if fewer than min_part_contexts datapoints of the part are eligible, the
             global same-dataset context is used and the row is flagged (matched_fallback = 1)
  other_of   {dataset: dataset}: the dataset that gives the "other" context (default: the next one in the list)
Every row records where its context came from (ctx_dataset, ctx_series, ctx_start, ctx_part) and the target's part.

Denoising and target-edit additions (2026-12-18, docs/missing-counterparts.md rows 20-21), also optional:
  smooth     {"window": w, "target": bool, "context": bool}: a centred moving average of w values over each whole
             series (missing values stay missing). Targets and contexts are chosen on the raw series, exactly as
             without smoothing; then the target values and/or the context values are taken from the smoothed series.
  edits      [{"name": n, "size": a}, ...]: extra no-context rows per target, the target with one value changed:
             value EDIT_AT (0-based) + a x the target's standard deviation; binned with the raw target's scale, so
             every other token is unchanged. condition = n.

Planting check (2026-12-18, G1 in docs/positioning.html), optional:
  oracle     true: one extra row per target, condition "oracle": the target after its own 512 preceding values,
             binned with the scale of those values, i.e. exactly a Chronos training example. Only a check that a
             planted target was learned (the positive control's ground truth), never an attack: the closed
             no-own-history rule still holds for every score.
  oracle_variants  extra rows that split the planting check (all binned with the scale of the target's own
             512-value history, so the target's tokens equal the trained ones): alone_hscale (no history), own64
             (the last 64 values of its history), other_hist (the next target's 512-value history, same dataset).

Output, in the config's "out" folder (as measure_ts): config.json, <model>/seed<s>/targets/<dataset>.parquet,
<model>/seed<s>/logprobs/<dataset>.parquet (one row per target, run, condition), run-<time>.json. Resumable.
"""

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from codec_ts import bin_values, future_logprobs, load_model, own_scale
from measure_ts import check_same_settings, write_parquet
from run_record import RunRecord
from ts_data import ALL_DATASETS, CATALOGUE, cut, download, load, parts_of

SKIP = 64           # each series' first 64 values: never a training target for Chronos (docs/point1-target.html)
PIECE = 512         # datapoint length (the most Chronos-T5's encoder reads)
MIN_PIECE = 100     # shorter pieces are not datapoints
TARGET = 64         # scored values: the datapoint's first 64 (Chronos-T5's prediction length)
HISTORY = 10        # S4: the 10 values before the datapoint
EDIT_AT = 32        # the target value that an edit changes (values 33-63 come after it)


def moving_average(y, w):
    """Centred moving average of w values; missing values are ignored in the mean and stay missing."""
    obs = np.isfinite(y)
    k = np.ones(w)
    num = np.convolve(np.where(obs, y, 0.0), k, mode="same")
    den = np.convolve(obs.astype(float), k, mode="same")
    out = (num / np.maximum(den, 1)).astype(np.float32)
    out[~obs] = np.nan
    return out


def datapoints(series):
    """[(series index, start, length)] of every datapoint; start is an index into the cut series."""
    out = []
    for j, y in enumerate(series):
        for s in range(SKIP, len(y), PIECE):
            n = min(PIECE, len(y) - s)
            if n >= MIN_PIECE:
                out.append((j, s, n))
    return out


def usable_context(y):
    return np.isfinite(y).any() and np.nanstd(y) > 0


def usable_target(y):
    t = y[:TARGET]
    return len(t) == TARGET and np.isfinite(t).all() and t.max() > t.min()


class DPTargets:
    """The chosen target datapoints (same fields as ts_data.Targets, plus the datapoint length)."""

    def __init__(self, series, chosen):
        self.chosen = chosen
        self.pool_index = [j for j, _, _ in chosen]
        self.start = [s for _, s, _ in chosen]
        self.length = [n for _, _, n in chosen]
        self.future = [series[j][s: s + TARGET].copy() for j, s, _ in chosen]
        self.history = [series[j][s - HISTORY: s].copy() for j, s, _ in chosen]

    def __len__(self):
        return len(self.chosen)


def select_datapoints(series, dps, n, seed):
    """Up to n target datapoints at random (seeded): the first n usable ones in a random order."""
    order = np.random.default_rng(seed).permutation(len(dps))
    chosen = []
    for k in order:
        j, s, m = dps[k]
        if usable_target(series[j][s: s + m]):
            chosen.append(dps[k])
            if len(chosen) == n:
                break
    return DPTargets(series, chosen)


def read_config():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    if "OUT" in os.environ:
        config["out"] = os.environ["OUT"]
    config.setdefault("datasets", list(CATALOGUE))
    return config


def trained_series(name):
    """All series of a dataset, with the held-out tail H cut off (float32)."""
    H = ALL_DATASETS[name]["H"]
    return [cut(np.asarray(y, dtype=np.float32), H) for y in load(name)[0]]


def dataset_scale(series):
    """Median over the series of their mean |value| (series without observed values ignored)."""
    s = [own_scale(y) for y in series if np.isfinite(y).any()]
    return float(np.median(s)) if s else 1.0


def pick_datapoint(series, dps, rng, exclude=None):
    """One random datapoint, whole (100-512 values), usable as context; never the target's own datapoint or its
    direct neighbours in the same series (exclude = (series, start) of the target)."""
    for k in rng.permutation(len(dps)):
        j, s, n = dps[k]
        if exclude is not None and j == exclude[0] and abs(s - exclude[1]) <= PIECE:
            continue
        y = series[j][s: s + n]
        if usable_context(y):
            return (int(j), int(s)), y.copy()
    raise RuntimeError("no usable context datapoint")


def eligible(dps, exclude):
    """How many of these datapoints may serve as context (not the target's own datapoint or its neighbours)."""
    j0, s0 = exclude
    return sum(1 for j, s, _ in dps if not (j == j0 and abs(s - s0) <= PIECE))


def contexts(cond_kinds, name, other_name, series, dps, other_series, other_dps, tg, i, run, seed,
             part_dps=None, min_part=5):
    """The context array per condition kind for target i in this run, the same-dataset context datapoint, and per
    kind where the context came from: (dataset, series, start, matched_fallback)."""
    base = [zlib.crc32(name.encode()), seed, run, i]
    exclude = (tg.pool_index[i], tg.start[i])
    src, same = pick_datapoint(series, dps, np.random.default_rng(base + [1]), exclude)
    out, where = {}, {}
    rng = np.random.default_rng(base + [2])
    for kind in cond_kinds:
        where[kind] = (name, src[0], src[1], 0)
        if kind == "same":
            out[kind] = same
        elif kind == "same_part":
            picked = None
            if part_dps is not None and eligible(part_dps, exclude) >= min_part:
                try:
                    picked = pick_datapoint(series, part_dps, np.random.default_rng(base + [4]), exclude)
                except RuntimeError:                    # every eligible datapoint of the part is flat or empty
                    picked = None
            if picked is not None:
                (j, s), out[kind] = picked
                where[kind] = (name, j, s, 0)
            else:
                out[kind] = same
                where[kind] = (name, src[0], src[1], 1)
        elif kind == "other":
            (j, s), o = pick_datapoint(other_series, other_dps,
                                       np.random.default_rng(base + [3, zlib.crc32(other_name.encode())]))
            out[kind] = (o / own_scale(o) * own_scale(same)).astype(np.float32)
            where[kind] = (other_name, j, s, 0)
        elif kind == "noise":
            x = rng.normal(np.nanmean(same), np.nanstd(same) + 1e-6, len(same)).astype(np.float32)
            x[np.isnan(same)] = np.nan
            out[kind] = x
        elif kind == "shuffled":
            x = same.copy()
            obs = np.isfinite(x)
            x[obs] = rng.permutation(x[obs])
            out[kind] = x
        else:
            raise ValueError(kind)
    return out, same, src, where


def clipped_share(tok, ids, mask):
    """Share of real value tokens that fell into the lowest or highest bin (beyond +-15 x scale)."""
    real = mask & (ids != tok.config.eos_token_id)
    if not real.any():
        return 0.0
    lo, hi = tok.config.n_special_tokens, tok.config.n_tokens - 1
    return float(np.mean((ids[real] == lo) | (ids[real] == hi)))


def encode(tok, ctx, history, target, scale, ctx_len, ctx_scale=None):
    """Encoder ids/mask for [ctx][history][end] and the target's labels, binned with one scale (the context with
    ctx_scale instead, if given: S5)."""
    eos = tok.config.eos_token_id
    parts_ids, parts_mask = [], []
    n_ctx = 0
    if ctx is not None and len(ctx):
        c = ctx[-ctx_len:]
        ci, cm = bin_values(tok, c, scale if ctx_scale is None else ctx_scale)
        parts_ids.append(ci); parts_mask.append(cm)
        n_ctx = int(cm.sum())
        ctx_clip = clipped_share(tok, ci, cm)
    else:
        ctx_clip = 0.0
    if history is not None and len(history):
        hi, hm = bin_values(tok, history, scale)
        parts_ids.append(hi); parts_mask.append(hm)
    ids = np.concatenate(parts_ids + [np.array([eos])]).astype(np.int64)
    mask = np.concatenate(parts_mask + [np.array([True])]).astype(bool)
    lab, lm = bin_values(tok, target, scale)
    return ids, mask, lab.astype(np.int64), n_ctx, ctx_clip, clipped_share(tok, lab, lm)


def dataset_rows(tok, config, name, other_name, series, dps, other_series, other_dps, tg, seed, dscale,
                 parts=None, dps_by_part=None):
    mode, own, ctx_len = config["scale"], config["own"], config["ctx_len"]
    kinds = config["conditions"]
    min_part = config.get("min_part_contexts", 5)
    rows, pairs = [], []
    for i in range(len(tg)):
        target = tg.future[i]
        tpart = str(parts[tg.pool_index[i]]) if parts is not None else ""
        none_where = dict(ctx_dataset="", ctx_series=-1, ctx_start=-1, ctx_part="", target_part=tpart,
                          matched_fallback=0)
        history = tg.history[i] if own else None
        per_run_none = mode == "context"
        if mode in ("target", "independent"):
            fixed_scale = own_scale(target)
        elif mode == "dataset":
            fixed_scale = dscale
        elif mode == "history":
            fixed_scale = own_scale(history)
        else:
            fixed_scale = None
        if not per_run_none:
            ids, mask, lab, n, cc, tc = encode(tok, None, history, target, fixed_scale, ctx_len)
            rows.append(dict(target=i, run=-1, condition="none", scale=fixed_scale, context_values=n,
                             ctx_clipped=cc, target_clipped=tc, ctx_same_series=0, **none_where))
            pairs.append(dict(ids=ids, mask=mask, labels=lab))
            if config.get("oracle"):
                h = tg.oracle[i]
                hs = own_scale(h)
                variants = [("oracle", h)] + [(v, None) for v in config.get("oracle_variants", [])]
                for cond, hist in variants:
                    if cond == "alone_hscale":          # no history, the target binned as in training
                        hist = None
                    elif cond == "own64":               # only the last 64 values of its own history
                        hist = h[-64:]
                    elif cond == "other_hist":          # another target's 512-value history, same dataset
                        hist = tg.oracle[(i + 1) % len(tg)]
                    ids, mask, lab, n, cc, tc = encode(tok, None, hist, target, hs, ctx_len)
                    rows.append(dict(target=i, run=-1, condition=cond, scale=hs, context_values=0,
                                     ctx_clipped=cc, target_clipped=tc, ctx_same_series=0, **none_where))
                    pairs.append(dict(ids=ids, mask=mask, labels=lab))
            for e in config.get("edits", []):
                edited = target.copy()
                edited[EDIT_AT] += e["size"] * float(np.std(target))
                ids, mask, lab, n, cc, tc = encode(tok, None, history, edited, fixed_scale, ctx_len)
                rows.append(dict(target=i, run=-1, condition=e["name"], scale=fixed_scale, context_values=n,
                                 ctx_clipped=cc, target_clipped=tc, ctx_same_series=0, **none_where))
                pairs.append(dict(ids=ids, mask=mask, labels=lab))
        for run in range(config["runs"]):
            ctxs, same, src, where = contexts(kinds, name, other_name, series, dps, other_series, other_dps, tg, i,
                                              run, seed, dps_by_part.get(tpart) if dps_by_part else None, min_part)
            same_series = int(src[0] == tg.pool_index[i])
            scale = own_scale(same) if mode == "context" else fixed_scale
            if per_run_none:
                ids, mask, lab, n, cc, tc = encode(tok, None, history, target, scale, ctx_len)
                rows.append(dict(target=i, run=run, condition="none", scale=scale, context_values=n,
                                 ctx_clipped=cc, target_clipped=tc, ctx_same_series=0, **none_where))
                pairs.append(dict(ids=ids, mask=mask, labels=lab))
            for kind in kinds:
                cs = own_scale(ctxs[kind][-ctx_len:]) if mode == "independent" else None
                ids, mask, lab, n, cc, tc = encode(tok, ctxs[kind], history, target, scale, ctx_len, cs)
                cd, cj, cs0, fb = where[kind]
                rows.append(dict(target=i, run=run, condition=kind, scale=scale, context_values=n,
                                 ctx_clipped=cc, target_clipped=tc,
                                 ctx_same_series=int(cd == name and cj == tg.pool_index[i]),
                                 ctx_dataset=cd, ctx_series=cj, ctx_start=cs0,
                                 ctx_part=str(parts[cj]) if (parts is not None and cd == name) else "",
                                 target_part=tpart, matched_fallback=fb))
                pairs.append(dict(ids=ids, mask=mask, labels=lab))
    return rows, pairs


def logprob_table(name, rows, logprobs):
    cols = {"dataset": [name] * len(rows)}
    for key in ["target", "run", "condition", "context_values", "ctx_same_series"]:
        cols[key] = [r[key] for r in rows]
    if "ctx_series" in rows[0]:
        for key in ["ctx_dataset", "ctx_series", "ctx_start", "ctx_part", "target_part", "matched_fallback"]:
            cols[key] = [r[key] for r in rows]
    for key in ["scale", "ctx_clipped", "target_clipped"]:
        cols[key] = pa.array([r[key] for r in rows], type=pa.float32())
    cols["logprobs"] = pa.array([lp.tolist() for lp in logprobs], type=pa.list_(pa.float32()))
    return pa.table(cols)


def main():
    config = read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    datasets = config["datasets"]
    other_of = config.get("other_of") or dict(zip(datasets, datasets[1:] + datasets[:1]))
    missing = [d for d in datasets if d not in other_of or other_of[d] == d or other_of[d] not in ALL_DATASETS]
    if missing:
        raise ValueError(f"other_of: no (or a self) partner for {missing}")
    part_cols = config.get("parts", {})
    if "same_part" in config["conditions"] and not part_cols:
        raise ValueError("condition same_part needs a 'parts' map")
    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in dict.fromkeys(datasets + [other_of[d] for d in datasets]):
            record.add_data(name, download(name))
        series_cache, written, skipped, windows, seconds = {}, 0, 0, 0, 0.0

        dps_cache, smooth_cache = {}, {}
        sm = config.get("smooth")
        if config.get("edits") and config["scale"] not in ("target", "independent"):
            raise ValueError("edits need a scale fixed by the raw target (scale 'target' or 'independent')")

        def series_of(name):
            if name not in series_cache:
                series_cache[name] = trained_series(name)
            return series_cache[name]

        def smoothed_of(name):
            if name not in smooth_cache:
                smooth_cache[name] = [moving_average(y, sm["window"]) for y in series_of(name)]
            return smooth_cache[name]

        def context_series(name):
            return smoothed_of(name) if sm and sm.get("context") else series_of(name)

        def dps_of(name):
            if name not in dps_cache:
                dps_cache[name] = datapoints(series_of(name))
            return dps_cache[name]

        def parts_and_dps(name):
            """Part label per series and the datapoints of each part (dataset order kept), or (None, None)."""
            if name not in part_cols:
                return None, None
            lab = parts_of(name, part_cols[name])
            if len(lab) != len(series_of(name)):
                raise ValueError(f"{name}: {len(lab)} part labels for {len(series_of(name))} series")
            by = {}
            for d in dps_of(name):
                by.setdefault(str(lab[d[0]]), []).append(d)
            return lab, by

        for model_name in config["models"]:
            p = Path(model_name)
            tag = f"{p.parent.parent.name}_{p.name}" if p.exists() else p.name
            tok, model = load_model(model_name)
            record.add_data(f"model:{tag}", model_name)
            print(f"{model_name} on {model.device}", flush=True)
            for seed in config["target_seeds"]:
                base = out / tag / f"seed{seed}"
                for name in datasets:
                    path = base / "logprobs" / f"{name}.parquet"
                    if path.exists():
                        skipped += 1
                        continue
                    tg = select_datapoints(series_of(name), dps_of(name), config["n_targets"], seed)
                    if len(tg) == 0:
                        print(f"  {name}: no targets", flush=True)
                        continue
                    if config.get("oracle"):
                        S0 = series_of(name)
                        tg.oracle = [S0[j][max(0, s - PIECE): s].copy() for j, s, _ in tg.chosen]
                    if sm and sm.get("target"):
                        S = smoothed_of(name)
                        tg.future = [S[j][s: s + TARGET].copy() for j, s, _ in tg.chosen]
                        assert all(np.isfinite(t).all() and t.max() > t.min() for t in tg.future), name
                    dscale = dataset_scale(series_of(name)) if config["scale"] == "dataset" else None
                    if dscale is not None:
                        record.note(f"dataset_scale:{name}", dscale)
                    lab, by_part = parts_and_dps(name)
                    rows, pairs = dataset_rows(tok, config, name, other_of[name], context_series(name), dps_of(name),
                                               context_series(other_of[name]), dps_of(other_of[name]), tg, seed,
                                               dscale, lab, by_part)
                    t0 = time.time()
                    logprobs = future_logprobs(model, pairs, batch_size=config["batch_size"])
                    seconds += time.time() - t0
                    windows += len(pairs)
                    tcols = {"target": list(range(len(tg))), "pool_index": tg.pool_index, "start": tg.start,
                             "datapoint_len": tg.length}
                    if lab is not None:
                        tcols["target_part"] = [str(lab[j]) for j in tg.pool_index]
                    write_parquet(pa.table(tcols),
                                  base / "targets" / f"{name}.parquet")
                    write_parquet(logprob_table(name, rows, logprobs), path)
                    written += 1
                    print(f"  {tag} seed{seed} {name:24s} {len(pairs):6d} windows, "
                          f"{windows / max(seconds, 1e-9):,.0f} windows/s so far", flush=True)
            del model
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{tag}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record.note("files_written", written)
        record.note("files_skipped", skipped)
        record.note("windows", windows)
        record.note("windows_per_s", round(windows / seconds, 1) if seconds else None)
    print(f"done: {written} files written, {skipped} already there")


if __name__ == "__main__":
    main()
