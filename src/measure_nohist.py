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
from ts_data import ALL_DATASETS, CATALOGUE, cut, download, load

SKIP = 64           # each series' first 64 values: never a training target for Chronos (docs/point1-target.html)
PIECE = 512         # datapoint length (the most Chronos-T5's encoder reads)
MIN_PIECE = 100     # shorter pieces are not datapoints
TARGET = 64         # scored values: the datapoint's first 64 (Chronos-T5's prediction length)
HISTORY = 10        # S4: the 10 values before the datapoint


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


def contexts(cond_kinds, name, other_name, series, dps, other_series, other_dps, tg, i, run, seed):
    """The context array per condition kind for target i in this run, plus the same-dataset context datapoint."""
    base = [zlib.crc32(name.encode()), seed, run, i]
    src, same = pick_datapoint(series, dps, np.random.default_rng(base + [1]), (tg.pool_index[i], tg.start[i]))
    out = {}
    rng = np.random.default_rng(base + [2])
    for kind in cond_kinds:
        if kind == "same":
            out[kind] = same
        elif kind == "other":
            _, o = pick_datapoint(other_series, other_dps, np.random.default_rng(base + [3, zlib.crc32(other_name.encode())]))
            out[kind] = (o / own_scale(o) * own_scale(same)).astype(np.float32)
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
    return out, same, src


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


def dataset_rows(tok, config, name, other_name, series, dps, other_series, other_dps, tg, seed, dscale):
    mode, own, ctx_len = config["scale"], config["own"], config["ctx_len"]
    kinds = config["conditions"]
    rows, pairs = [], []
    for i in range(len(tg)):
        target = tg.future[i]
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
                             ctx_clipped=cc, target_clipped=tc, ctx_same_series=0))
            pairs.append(dict(ids=ids, mask=mask, labels=lab))
        for run in range(config["runs"]):
            ctxs, same, src = contexts(kinds, name, other_name, series, dps, other_series, other_dps, tg, i, run, seed)
            same_series = int(src[0] == tg.pool_index[i])
            scale = own_scale(same) if mode == "context" else fixed_scale
            if per_run_none:
                ids, mask, lab, n, cc, tc = encode(tok, None, history, target, scale, ctx_len)
                rows.append(dict(target=i, run=run, condition="none", scale=scale, context_values=n,
                                 ctx_clipped=cc, target_clipped=tc, ctx_same_series=0))
                pairs.append(dict(ids=ids, mask=mask, labels=lab))
            for kind in kinds:
                cs = own_scale(ctxs[kind][-ctx_len:]) if mode == "independent" else None
                ids, mask, lab, n, cc, tc = encode(tok, ctxs[kind], history, target, scale, ctx_len, cs)
                rows.append(dict(target=i, run=run, condition=kind, scale=scale, context_values=n,
                                 ctx_clipped=cc, target_clipped=tc, ctx_same_series=same_series if kind != "other" else 0))
                pairs.append(dict(ids=ids, mask=mask, labels=lab))
    return rows, pairs


def logprob_table(name, rows, logprobs):
    cols = {"dataset": [name] * len(rows)}
    for key in ["target", "run", "condition", "context_values", "ctx_same_series"]:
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
    other_of = dict(zip(datasets, datasets[1:] + datasets[:1]))
    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in datasets:
            record.add_data(name, download(name))
        series_cache, written, skipped, windows, seconds = {}, 0, 0, 0, 0.0

        dps_cache = {}

        def series_of(name):
            if name not in series_cache:
                series_cache[name] = trained_series(name)
            return series_cache[name]

        def dps_of(name):
            if name not in dps_cache:
                dps_cache[name] = datapoints(series_of(name))
            return dps_cache[name]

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
                    dscale = dataset_scale(series_of(name)) if config["scale"] == "dataset" else None
                    if dscale is not None:
                        record.note(f"dataset_scale:{name}", dscale)
                    rows, pairs = dataset_rows(tok, config, name, other_of[name], series_of(name), dps_of(name),
                                               series_of(other_of[name]), dps_of(other_of[name]), tg, seed, dscale)
                    t0 = time.time()
                    logprobs = future_logprobs(model, pairs, batch_size=config["batch_size"])
                    seconds += time.time() - t0
                    windows += len(pairs)
                    write_parquet(pa.table({"target": list(range(len(tg))), "pool_index": tg.pool_index,
                                            "start": tg.start, "datapoint_len": tg.length}),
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
