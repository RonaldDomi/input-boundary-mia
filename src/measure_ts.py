"""CoDeC on Chronos-T5 as a GPU job: per-step log-probs of every target's future, with and without context.

For each model, target seed and dataset: select the targets (one window per series), score each target once
without anything in front (condition "none"), then, for every run, with each condition in front:
  same       windows of other series of the same dataset (the CoDeC context)
  same_all   the same, but drawn from a pool of up to `pool_size` usable series of the dataset (not only the targets)
  noise      each piece of the "same" context replaced by Gaussian noise with that piece's mean and spread
  shuffled   each piece of the "same" context with its values in random order
  other      windows of targets of another dataset (fixed pairing of datasets), rescaled to the target's level
  fixed      a fixed prefix (src/prefixes.py, "source" usgs | london | synth), the same for every target and dataset,
             each piece mapped to the own history's mean and std; run k uses fixed prefix k (docs/prefix-mia-plan.md)
  jitter     no context: the target's own history with Gaussian noise added (sigma = `sigma` x the history's
             standard deviation), binned with the ORIGINAL scale so the future's tokens stay the same
             (a perturbation of the target itself, as in Noisy Neighbors / MERLIN)
With "stats": true in the config, the no-context rows also store, per future step, the mean and standard
deviation of the log-prob under the model's own predicted distribution (for Min-K%++).
Only raw per-step log-probs are saved ("compute once, score many times"); every score comes from these files.

Target modes:
  random     one window per series at a random valid position (ts_data.select_targets, the default)
  split      within-series time split for seen in-domain datasets (held-out last H values): for each series, one
             window whose future is the H held-out values and one window of the same length inside the trained
             part, both with OWN values of history; row field `part` = "heldout" or "trained"

    CONFIG=jobs/e2_sweep.json uv run python src/measure_ts.py

Output, in the config's "out" folder:
    config.json                                  the settings; a rerun with different settings stops
    <model>/seed<s>/targets/<dataset>.parquet    which series and positions were chosen
    <model>/seed<s>/logprobs/<dataset>.parquet   one row per (target, run, condition)
    run-<time>.json                              the run record
Resumable: an existing dataset file is skipped.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from codec_ts import (bin_values, context_order, encoder_input, future_labels, future_logprobs, load_model,
                      own_scale, values_context)
from codec_q import native_loc_scale
from prefixes import SOURCES, base_name, fixed_pieces, is_surrogate, match_piece, prefixes_table, surrogate_targets
from run_record import RunRecord
from ts_data import ALL_DATASETS, CATALOGUE, MIN_FUTURE, OWN, Targets, cut, download, load, select_targets, valid_starts

RESUME_FREE = {"batch_size", "targets_per_batch", "out"}


def read_config():
    config = json.loads(Path(os.environ.get("CONFIG", "jobs/e2_sweep.json")).read_text())
    if "OUT" in os.environ:   # for local tests
        config["out"] = os.environ["OUT"]
    config.setdefault("datasets", list(CATALOGUE))
    return config


def check_same_settings(out, config):
    path = out / "config.json"
    if not path.exists():
        path.write_text(json.dumps(config, indent=2))
        return
    saved = json.loads(path.read_text())
    changed = {k for k in config.keys() | saved.keys() if k not in RESUME_FREE and config.get(k) != saved.get(k)}
    if changed:
        raise SystemExit(f"{out} was made with other settings ({sorted(changed)}); use a new 'out' folder")


def write_parquet(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------- targets

def split_targets(name, series, n, seed):
    """Within-series time split: per series a held-out window and a trained window with the same future length.

    The held-out future = the last H values of the series (never trained on); the trained future = H values at a
    random valid position before the cut. Both have OWN values of own history. Returned as one Targets object
    with 2 entries per series (held-out first) and the list of parts.
    """
    H = ALL_DATASETS[name]["H"]
    if H < MIN_FUTURE:
        return Targets([], [], [], []), []
    rng = np.random.default_rng(seed)
    pool_index, start, history, future, parts = [], [], [], [], []
    for j in rng.permutation(len(series)):
        y = series[j]
        trained = cut(y, H)
        s_held = len(y) - H
        held_ok = s_held >= OWN and not np.isnan(y[s_held:]).any() and np.nanstd(y[s_held - OWN:]) > 0
        starts = valid_starts(trained, OWN, H)
        if not held_ok or len(starts) == 0:
            continue
        s_tr = int(rng.choice(starts))
        for part, yy, s in [("heldout", y, s_held), ("trained", trained, s_tr)]:
            pool_index.append(int(j)); start.append(s)
            history.append(yy[s - OWN: s]); future.append(yy[s: s + H]); parts.append(part)
        if len(future) >= 2 * n:
            break
    return Targets(pool_index, start, history, future), parts


def pool_of(name, series, seed, pool_size):
    """Up to pool_size usable series of the dataset, each with its own random window (context material only)."""
    return select_targets(name, series, n=pool_size, seed=seed + 1000)


def targets_table(tg, parts=None, values=False):
    """Which series and positions were chosen; with values=True (surrogates) also the history and future values."""
    cols = {"target": list(range(len(tg))), "pool_index": tg.pool_index, "start": tg.start,
            "future_len": [len(f) for f in tg.future]}
    if parts is not None:
        cols["part"] = parts
    if values:
        cols["history"] = pa.array([np.asarray(h).tolist() for h in tg.history], type=pa.list_(pa.float32()))
        cols["future"] = pa.array([np.asarray(f).tolist() for f in tg.future], type=pa.list_(pa.float32()))
    return pa.table(cols)


# ---------------------------------------------------------------- contexts

def make_pieces(kind, name, tg, i, run, seed, length, pool, other_tg, source=None):
    """The context pieces for target i in this run, or None if the condition does not exist for it."""
    if kind == "fixed":
        own = native_loc_scale(tg.history[i])
        return [match_piece(p, *own) for p in fixed_pieces(source, run, length)]
    name = base_name(name)
    order = context_order(len(tg), i, run) if seed == 0 else np.random.default_rng([seed, run, i]).permutation(len(tg))
    order = np.array([j for j in order if tg.pool_index[j] != tg.pool_index[i]])   # never the target's own series
    if kind == "same":
        return values_context(tg, order, length)
    if kind == "same_all":
        own_series = tg.pool_index[i]
        p_order = np.random.default_rng([seed, run, i, 7]).permutation(len(pool))
        p_order = np.array([j for j in p_order if pool.pool_index[j] != own_series])
        return values_context(pool, p_order, length)
    if kind == "other":
        # rescaled to the target's level: with one shared scale, another dataset's values are often far larger or
        # smaller than the target's and would end up clipped into a flat line; this way the control is "a foreign
        # series shape at the target's size"
        o_order = np.random.default_rng([seed, run, i, 11]).permutation(len(other_tg))
        level = own_scale(tg.history[i])
        return [p / own_scale(p) * level for p in values_context(other_tg, o_order, length)]
    real = values_context(tg, order, length)
    rng = np.random.default_rng([list(ALL_DATASETS).index(name), i, run] + ([seed] if seed else []))
    if kind == "noise":
        return [rng.normal(np.nanmean(p), np.nanstd(p) + 1e-6, len(p)).astype(np.float32) for p in real]
    if kind == "shuffled":
        return [rng.permutation(p) for p in real]
    raise ValueError(kind)


def jitter_input(tok, name, tg, i, run, seed, sigma):
    """The target's own history plus Gaussian noise, binned with the original history's scale."""
    h = tg.history[i]
    rng = np.random.default_rng([list(ALL_DATASETS).index(base_name(name)), i, run, seed, int(sigma * 1000)])
    noisy = h + rng.normal(0, sigma * (np.nanstd(h) + 1e-6), len(h)).astype(np.float32)
    scale = own_scale(h)
    ids, mask = bin_values(tok, noisy, scale)
    return np.concatenate([ids, [tok.config.eos_token_id]]).astype(np.int64), np.concatenate([mask, [True]]), scale


def dataset_rows(tok, name, tg, conditions, runs, seed, pool, other_tg, scaling, separator):
    rows, pairs = [], []
    for i in range(len(tg)):
        ids, mask, scale, _, _ = encoder_input(tok, tg.history[i], [], separator, scaling=scaling)
        rows.append(dict(target=i, run=-1, condition="none", context_values=0, clipped=0.0))
        pairs.append(dict(ids=ids, mask=mask, labels=future_labels(tok, tg.future[i], scale)))
        for run in range(runs):
            for cond in conditions:
                if cond["kind"] == "jitter":
                    ids, mask, scale = jitter_input(tok, name, tg, i, run, seed, cond["sigma"])
                    rows.append(dict(target=i, run=run, condition=cond["name"], context_values=0, clipped=0.0))
                    pairs.append(dict(ids=ids, mask=mask, labels=future_labels(tok, tg.future[i], scale)))
                    continue
                pieces = make_pieces(cond["kind"], name, tg, i, run, seed, cond["length"], pool, other_tg,
                                     cond.get("source"))
                if pieces is None:
                    continue
                ids, mask, scale, n_ctx, clipped = encoder_input(tok, tg.history[i], pieces, separator, scaling=scaling)
                rows.append(dict(target=i, run=run, condition=cond["name"], context_values=n_ctx, clipped=clipped))
                pairs.append(dict(ids=ids, mask=mask, labels=future_labels(tok, tg.future[i], scale)))
    return rows, pairs


@torch.no_grad()
def predictive_stats(model, pairs, batch_size):
    """Per future step: mean and standard deviation of log p over the model's own predicted distribution."""
    device, mus, sds = model.device, [], []
    for b in range(0, len(pairs), batch_size):
        batch = pairs[b: b + batch_size]
        width, k = max(len(p["ids"]) for p in batch), max(len(p["labels"]) for p in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long); mask = torch.zeros(len(batch), width, dtype=torch.bool)
        labels = torch.full((len(batch), k), -100, dtype=torch.long)
        for r, p in enumerate(batch):
            ids[r, width - len(p["ids"]):] = torch.from_numpy(p["ids"]); mask[r, width - len(p["mask"]):] = torch.from_numpy(p["mask"])
            labels[r, :len(p["labels"])] = torch.from_numpy(p["labels"])
        logp = torch.log_softmax(model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).logits.float(), -1)
        p = logp.exp()
        mu = (p * logp).sum(-1)
        sd = ((p * (logp - mu[..., None]) ** 2).sum(-1)).sqrt()
        for r, pr in enumerate(batch):
            mus.append(mu[r, :len(pr["labels"])].cpu().numpy().astype(np.float32))
            sds.append(sd[r, :len(pr["labels"])].cpu().numpy().astype(np.float32))
    return mus, sds


def logprob_table(name, rows, logprobs, parts=None, stats=None):
    cols = {"dataset": [name] * len(rows)}
    for key in ["target", "run", "condition", "context_values", "clipped"]:
        cols[key] = [r[key] for r in rows]
    if parts is not None:
        cols["part"] = [parts[r["target"]] for r in rows]
    cols["logprobs"] = pa.array([lp.tolist() for lp in logprobs], type=pa.list_(pa.float32()))
    if stats is not None:      # only for the no-context rows; empty lists elsewhere
        mus, sds = stats
        cols["pred_mean"] = pa.array([m.tolist() if m is not None else [] for m in mus], type=pa.list_(pa.float32()))
        cols["pred_std"] = pa.array([s.tolist() if s is not None else [] for s in sds], type=pa.list_(pa.float32()))
    return pa.table(cols)


# ---------------------------------------------------------------- main

def main():
    config = read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    conditions = config["conditions"]
    datasets = config["datasets"]
    other_of = dict(zip(datasets, datasets[1:] + datasets[:1]))   # each dataset borrows "other" context from the next

    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in dict.fromkeys(base_name(n) for n in datasets):
            record.add_data(name, download(name))
        fixed = sorted({c["source"] for c in conditions if c["kind"] == "fixed"})
        for src in fixed:
            if src in SOURCES:
                record.add_data(SOURCES[src], download(SOURCES[src]))
        if fixed:
            write_parquet(prefixes_table(fixed, config["runs"]), out / "prefixes.parquet")
        written, skipped, windows, seconds = 0, 0, 0, 0.0
        for model_name in config["models"]:
            tok, model = load_model(model_name)
            p = Path(model_name)   # checkpoint paths: "group_a_step-16000" (as measure_q.model_tag), so groups don't collide
            tag = f"{p.parent.parent.name}_{p.name}" if p.exists() else p.name
            record.add_data(f"model:{tag}", model_name)
            print(f"{model_name} on {model.device}", flush=True)
            for seed in config["target_seeds"]:
                base = out / tag / f"seed{seed}"
                cache = {}
                def targets_for(name):
                    if name not in cache:
                        base_ds = base_name(name)
                        series = load(base_ds)[0]
                        if config.get("target_mode", "random") == "split":
                            tg, parts = split_targets(base_ds, series, config["n_targets"], seed)
                        else:
                            tg, parts = select_targets(base_ds, series, n=config["n_targets"], seed=seed), None
                        if is_surrogate(name):
                            tg = surrogate_targets(tg, name, seed)
                        pool = pool_of(base_ds, series, seed, config.get("pool_size", 1000)) \
                            if any(c["kind"] == "same_all" for c in conditions) else None
                        cache[name] = (tg, parts, pool)
                    return cache[name]
                for name in datasets:
                    path = base / "logprobs" / f"{name}.parquet"
                    if path.exists():
                        skipped += 1
                        continue
                    tg, parts, pool = targets_for(name)
                    if len(tg) == 0:
                        print(f"  {name}: no targets", flush=True)
                        continue
                    other_tg = targets_for(other_of[name])[0] if any(c["kind"] == "other" for c in conditions) else None
                    rows, pairs = dataset_rows(tok, name, tg, conditions, config["runs"], seed, pool, other_tg,
                                               config.get("scaling", "shared"), config.get("separator", "none"))
                    t0 = time.time()
                    logprobs = future_logprobs(model, pairs, batch_size=config["batch_size"])
                    stats = None
                    if config.get("stats"):
                        base_idx = [k for k, r in enumerate(rows) if r["condition"] == "none"]
                        mu, sd = predictive_stats(model, [pairs[k] for k in base_idx], config["batch_size"])
                        mus, sds = [None] * len(rows), [None] * len(rows)
                        for k, m, s_ in zip(base_idx, mu, sd):
                            mus[k], sds[k] = m, s_
                        stats = (mus, sds)
                    seconds += time.time() - t0
                    windows += len(pairs)
                    write_parquet(targets_table(tg, parts, is_surrogate(name)), base / "targets" / f"{name}.parquet")
                    write_parquet(logprob_table(name, rows, logprobs, parts, stats), path)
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
