"""ReCaLL / Con-ReCall prefixes on Chronos-T5 (docs/recall-prefix-map.html, jobs/recall_map.json; 2026-11-18): every
target scored with a FIXED prefix in front, a non-member one (side "nm", Job A) and a member one (side "m", Job B).

Targets: exactly NH2's and the target-alone runs' (measure_nohist.select_datapoints, same n_targets and seed): the
first 64 values of a datapoint, binned with their own scale (S5). The "alone" score comes from measure_alone.

Prefix of a target dataset D, side s, set k, shape: pieces of the source dataset of jobs/recall_map.json:
  pool     the source's series as the runs read them (trained part: held-out tails cut), optionally only an M4 part
           ("part") or only AEMO units of one shape ("units"); each series cut from its first value into consecutive
           chunks of up to the shape's length L (512 for one piece, 256 for two). Candidates: chunks that are not
           flat and hold at least 90% as many observed values as the best chunk of the source (L if the source has
           complete chunks; else as many as it allows, never cut shorter; gaps are masked, as in NH2).
  sets     a seeded order of the candidates (seed from the source, filter and shape only, so every dataset with
           the same source gets the same prefix; e.g. wiki_daily_100k and wiki_pageviews_2026: the twin test);
           candidates that touch none of the source's own targets come first; set k = the next `count` chunks.
  encoding [piece 1][piece 2][end token] in the encoder, each piece binned with its own scale (S5); the target in
           the decoder (teacher forcing). The prefix is the same for every target of D, so its encoder output is
           computed once and reused for all targets (checked against the plain model call in check_prefix.py).
Dropped targets: a target of D whose datapoint is a prefix piece of D itself, or next to one in the same series
(|start difference| <= 512, NH2's rule), in any side, set or shape: dropped from every condition, so all conditions
of D are scored on the same targets.

    CONFIG=jobs/prefix_small.json uv run python src/measure_prefix.py

Output, in the config's "out" folder: config.json, <model>/seed<s>/targets/<D>.parquet (all NH2 targets, with a
"kept" flag), <model>/seed<s>/prefixes/<D>.parquet (one row per side, set, shape: source, kind, the pieces),
<model>/seed<s>/logprobs/<D>.parquet (one row per kept target, side, set, shape: per-value log-probs; written last,
so its presence means D is done), run-<time>.json. Resumable.
"""

import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

import measure_nohist as M
from codec_ts import bin_values, load_model, own_scale
from measure_ts import check_same_settings, write_parquet
from run_record import RunRecord
from ts_data import ALL_DATASETS, EXTRA_DIR, download, parts_of

MIN_OBSERVED = 0.9
SHAPES = {"1x512": (512, 1), "2x256": (256, 2)}


def unit_kind(y, hours):
    """An AEMO unit by the shape of its output: solar-like (night ~0, day not), baseload-like (mean / max > 0.6),
    mostly zero (day and night), wind-like (the rest), empty."""
    y = np.asarray(y, dtype=float)
    mx = np.nanmax(y) if np.isfinite(y).any() else 0
    if not mx > 0:
        return "empty"
    night, ok = (hours >= 21) | (hours <= 3), np.isfinite(y)
    nz, dz = np.mean(np.abs(y[night & ok]) < 0.01 * mx), np.mean(np.abs(y[~night & ok]) < 0.01 * mx)
    return ("solar-like" if nz > 0.8 and dz < 0.5 else "baseload-like" if np.nanmean(y) / mx > 0.6
            else "mostly zero" if dz > 0.8 else "wind-like")


def series_filter(source, spec, series):
    """Indices of the source's series in the pool (all, one M4 part, or one kind of AEMO unit); with "median_band"
    [lo, hi] only series whose median (over the "last" window, if given) lies in the band."""
    keep = _series_filter(source, spec, series)
    if "median_band" in spec:
        lo, hi = spec["median_band"]
        w = spec.get("last")
        keep = [j for j in keep if lo <= np.nanmedian(series[j][-w:] if w else series[j]) <= hi]
    return keep


def _series_filter(source, spec, series):
    if "part" in spec:
        lab = parts_of(source, "category")
        return [j for j in range(len(series)) if lab[j] == spec["part"]]
    if "units" in spec:
        starts = pd.read_parquet(EXTRA_DIR / f"{source}.parquet", columns=["start"])["start"]
        return [j for j, (y, t0) in enumerate(zip(series, starts))
                if unit_kind(y, (pd.Timestamp(t0).hour + np.arange(len(y))) % 24) == spec["units"]]
    return list(range(len(series)))


def candidates(series, keep, L, last=None, max_zero=None):
    """(series, start, length) chunks of up to L values from the start of each kept series (or of its last `last`
    values), not flat (and with at most `max_zero` zeros among the observed values, if given); only those with the
    most observed values (at least 90% of the best chunk's), so a prefix holds as many values as the source allows
    (gaps are masked, as in NH2's contexts)."""
    out = []
    for j in keep:
        y = series[j]
        first = max(0, len(y) - last) if last else 0
        for a in range(first, len(y), L):
            c = y[a: a + L]
            if max_zero is not None and np.isfinite(c).any() and np.nanmean(c[np.isfinite(c)] == 0) > max_zero:
                continue
            if np.isfinite(c).any() and np.nanstd(c) > 0:
                out.append((j, a, len(c), int(np.isfinite(c).sum())))
    if not out:
        raise RuntimeError("no usable prefix chunk")
    best = max(o for *_, o in out)
    return [(j, a, n) for j, a, n, o in out if o >= MIN_OBSERVED * best]


def touches(piece, target):
    """NH2's rule: the same series and starts at most 512 apart (the target's own datapoint or a neighbour)."""
    return piece[0] == target[0] and abs(piece[1] - target[1]) <= M.PIECE


def prefix_sets(source, spec, shape, n_sets, series, source_targets):
    """n_sets lists of pieces (series, start, length) for one source, filter and shape."""
    L, count = SHAPES[shape]
    cands = candidates(series, series_filter(source, spec, series), L, spec.get("last"), spec.get("max_zero"))
    flt = spec.get("part") or spec.get("units") or ""
    extra = [f"{k}={spec[k]}" for k in ("last", "median_band", "max_zero") if k in spec]
    if extra:                       # only the prefix-swap specs have these; the map runs' seeds are unchanged
        flt = "|".join([flt] + extra)
    order = np.random.default_rng([zlib.crc32(source.encode()), zlib.crc32(flt.encode()), L, count]).permutation(
        len(cands))
    free = [cands[k] for k in order if not any(touches(cands[k], t) for t in source_targets)]
    busy = [cands[k] for k in order if any(touches(cands[k], t) for t in source_targets)]
    pool = free + busy
    need = n_sets * count
    if len(pool) < need:   # tiny sources: reuse chunks across sets (recorded; sets are then not all distinct)
        pool = (pool * (need // len(pool) + 1))[:need]
    return [pool[k * count: (k + 1) * count] for k in range(n_sets)]


def encoder_input(tok, series, pieces):
    """[piece 1][piece 2][end token], each piece binned with its own scale; the number of observed values."""
    ids, mask = [], []
    for j, a, n in pieces:
        c = series[j][a: a + n]
        i, m = bin_values(tok, c, own_scale(c))
        ids.append(i)
        mask.append(m)
    ids = np.concatenate(ids + [np.array([tok.config.eos_token_id])]).astype(np.int64)
    mask = np.concatenate(mask + [np.array([True])]).astype(bool)
    return ids, mask


@torch.no_grad()
def score_with_prefix(model, ids, mask, labels, per_batch):
    """Per-value log-probs of each target (rows of labels) with one fixed encoder input in front."""
    dev = model.device
    ids_t = torch.from_numpy(ids)[None].to(dev)
    mask_t = torch.from_numpy(mask)[None].to(dev)
    hidden = model.encoder(input_ids=ids_t, attention_mask=mask_t).last_hidden_state
    out = np.empty(labels.shape, np.float32)
    for b in range(0, len(labels), per_batch):
        lab = torch.from_numpy(labels[b: b + per_batch]).to(dev)
        B = len(lab)
        logits = model(encoder_outputs=(hidden.expand(B, -1, -1),), attention_mask=mask_t.expand(B, -1),
                       labels=lab).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        out[b: b + B] = logp.gather(-1, lab[..., None])[..., 0].cpu().numpy()
    return out


def main():
    config = M.read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    pmap = json.loads(Path(config["map"]).read_text())["map"] if "map" in config else None
    plist = config.get("prefixes")      # prefix-swap runs: the same named prefixes for every target
    datasets, n_sets, shapes = config["datasets"], config["sets"], config["shapes"]
    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        sources = ({sp["source"] for sp in plist} if plist else {pmap[d][s]["source"] for d in datasets
                                                                for s in ("nm", "m")})
        for name in dict.fromkeys(datasets + sorted(sources)):
            record.add_data(name, download(name))
        record.add_data("prefixes", config.get("map") or "config: prefixes")
        series_cache, target_cache, set_cache = {}, {}, {}

        def series_of(name):
            if name not in series_cache:
                series_cache[name] = M.trained_series(name)
            return series_cache[name]

        def targets_of(name, seed):
            """The NH2 targets of an evaluated dataset (none for a prefix-only source)."""
            if name not in datasets:
                return None
            if (name, seed) not in target_cache:
                S = series_of(name)
                target_cache[name, seed] = M.select_datapoints(S, M.datapoints(S), config["n_targets"], seed)
            return target_cache[name, seed]

        def sets_of(spec, shape, seed):
            spec = {k: v for k, v in spec.items() if k not in ("name", "kind", "family", "why")}
            key = (json.dumps(spec, sort_keys=True), shape, seed)
            if key not in set_cache:
                src = spec["source"]
                tg = targets_of(src, seed)
                st = list(zip(tg.pool_index, tg.start)) if tg is not None else []
                set_cache[key] = prefix_sets(src, spec, shape, n_sets, series_of(src), st)
            return set_cache[key]

        written, skipped, rows_scored, seconds = 0, 0, 0, 0.0
        for model_name in config["models"]:
            tag = Path(model_name).name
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
                    tg = targets_of(name, seed)
                    if len(tg) == 0:
                        print(f"  {name}: no targets", flush=True)
                        continue
                    # every prefix of this dataset, then the targets they touch
                    if plist:
                        conds = [(sp["name"], k, shape, sp, sets_of(sp, shape, seed)[k])
                                 for sp in plist for shape in shapes for k in range(n_sets)]
                    else:
                        conds = [(side, k, shape, pmap[name][side], sets_of(pmap[name][side], shape, seed)[k])
                                 for side in ("nm", "m") for shape in shapes for k in range(n_sets)]
                    own = [p for _, _, _, spec, pieces in conds if spec["source"] == name for p in pieces]
                    kept = np.array([not any(touches(p, t) for p in own) for t in zip(tg.pool_index, tg.start)])
                    idx = np.flatnonzero(kept)
                    labels = np.stack([M.encode(tok, None, None, tg.future[i], own_scale(tg.future[i]), 0)[2]
                                       for i in idx])
                    lp_rows, pre_rows = [], []
                    t0 = time.time()
                    for side, k, shape, spec, pieces in conds:
                        S = series_of(spec["source"])
                        ids, mask = encoder_input(tok, S, pieces)
                        lp = score_with_prefix(model, ids, mask, labels, config["targets_per_batch"])
                        lp_rows += [dict(target=int(i), side=side, set=k, shape=shape, logprobs=lp[r].tolist())
                                    for r, i in enumerate(idx)]
                        pre_rows.append(dict(side=side, set=k, shape=shape, source=spec["source"], kind=spec["kind"],
                                             family=spec.get("family", ""),
                                             filter=spec.get("part") or spec.get("units") or "",
                                             series=[int(p[0]) for p in pieces], start=[int(p[1]) for p in pieces],
                                             length=[int(p[2]) for p in pieces],
                                             prefix_values=int(mask[:-1].sum())))
                    seconds += time.time() - t0
                    rows_scored += len(lp_rows)
                    write_parquet(pa.table({"target": list(range(len(tg))), "pool_index": tg.pool_index,
                                            "start": tg.start, "datapoint_len": tg.length, "kept": kept.tolist()}),
                                  base / "targets" / f"{name}.parquet")
                    write_parquet(pa.Table.from_pylist(pre_rows), base / "prefixes" / f"{name}.parquet")
                    t = pa.Table.from_pylist([{k: v for k, v in r.items() if k != "logprobs"} for r in lp_rows])
                    t = t.append_column("logprobs", pa.array([r["logprobs"] for r in lp_rows],
                                                             type=pa.list_(pa.float32())))
                    write_parquet(t, path)
                    written += 1
                    print(f"  {tag} seed{seed} {name:24s} {len(idx):5d} of {len(tg):5d} targets kept, "
                          f"{rows_scored / max(seconds, 1e-9):,.0f} sequences/s so far", flush=True)
            del model
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{tag}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record.note("files_written", written)
        record.note("files_skipped", skipped)
        record.note("sequences", rows_scored)
        record.note("sequences_per_s", round(rows_scored / seconds, 1) if seconds else None)
    print(f"done: {written} files written, {skipped} already there")


if __name__ == "__main__":
    main()
