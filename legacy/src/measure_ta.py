"""Our score on TSFMAudit's pool (docs/tsfmaudit-plan.md, version 1, section 5), as a GPU job.

For every model, dataset and series of data/ta_pool/pool.parquet (src/ta_pool.py): own history s[:128], future
s[128:152] (TSFMAudit's window), forecast without anything in front (condition "none") and, for each run, with each
condition of the config in front:

  pre_same_matched      histories s_j[:128] of other series of the same dataset (in context_order(n, i, run) order,
                        never the target's own), 384 values; each piece affinely mapped to the own history's mean/std
  pre_same_shared       the same pieces unchanged, the row normalized with the own history's mean/std (Bolt, TiRex)
  pre_noise_matched     Gaussian noise with each same-dataset piece's mean/std, then matched
  pre_other_matched     histories of series of the next dataset in the pool list, then matched
  pre_same_concurrent_matched   the other series' whole 152-value windows (same dates as the target's future), cut
                        from the front to 384 values, then matched: the naive design, a sensitivity check

Saved per row ("compute once, score many times"): qloss9 (per step, scaled mean quantile loss over the levels
0.1-0.9, codec_q.scaled_qloss), ae50 (per step, |y - median| / s), width80 (mean (q0.9 - q0.1) / s), the raw quantiles
divided by s (float16; no-context row and run 0 only), n_context, prefix_z5, own_std (< 1e-6 = flat history,
excluded from the primary analysis).

    CONFIG=jobs/ta1_ours.json uv run python src/measure_ta.py

Output, in the config's "out" folder: config.json; <model>/qloss/<dataset-file>.parquet; run-<time>.json.
Resumable: an existing dataset file is skipped.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from codec import context_order
from codec_q import LEVELS9, native_loc_scale, own_scale, scaled_qloss
from measure_q import match_piece
from measure_ts import check_same_settings, write_parquet
from run_record import RunRecord
from ta_models import load
from ta_pool import OUT as POOL_DIR, pool_table

OWN, HORIZON, PREFIX = 128, 24, 384
QUANTILE_RUNS = 1


def read_config():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    if "OUT" in os.environ:   # for local tests
        config["out"] = os.environ["OUT"]
    return config


def file_name(dataset):
    return dataset.replace("/", "__")


def load_pool(window="first"):
    """{dataset: (n, 152) float32 array of its series}, in the order of metadata/tsfmaudit_pool.csv.

    window "first" = TSFMAudit's window (the first 152 values); "late" = the last 152 values of the same series
    (the window-position diagnostic, plan section 12; series without a late window are left out)."""
    pool = pd.read_parquet(POOL_DIR / "pool.parquet")
    column = {"first": "values", "late": "late"}[window]
    out = {}
    for name in pool_table().name:
        rows = pool[pool.dataset == name].sort_values("series")
        if len(rows) == 0:                                  # a partial pool (local tests)
            continue
        arr = np.stack(rows[column].to_numpy()).astype(np.float32)
        out[name] = arr[np.isfinite(arr).all(axis=1)]
    return out


def prefix_pieces(kind, names, data, d, i, run):
    """The pieces in front of series i of dataset names[d] (earliest first), before any scaling."""
    series = data[names[d]]
    order = context_order(len(series), i, run)
    if kind in ("same", "noise"):
        pieces = [series[j, :OWN] for j in order[: PREFIX // OWN]][::-1]
        if kind == "noise":
            rng = np.random.default_rng([d, i, run, 31])
            pieces = [rng.normal(p.mean(), p.std() + 1e-6, len(p)).astype(np.float32) for p in pieces]
        return pieces
    if kind == "other":
        other = data[names[(d + 1) % len(names)]]
        o_order = np.random.default_rng([d, i, run, 11]).permutation(len(other))
        return [other[j, :OWN] for j in o_order[: PREFIX // OWN]][::-1]
    if kind == "concurrent":
        pieces, total = [], 0
        for j in order:
            pieces.insert(0, series[j])
            total += len(series[j])
            if total >= PREFIX:
                break
        pieces[0] = pieces[0][total - PREFIX:]
        return pieces
    raise ValueError(kind)


KIND = {"pre_same_matched": ("same", "matched"), "pre_same_shared": ("same", "shared"),
        "pre_noise_matched": ("noise", "matched"), "pre_other_matched": ("other", "matched"),
        "pre_same_concurrent_matched": ("concurrent", "matched")}


def dataset_inputs(names, data, d, conditions, runs):
    """Rows (facts) and model inputs (context, force) for every series of dataset names[d]."""
    series = data[names[d]]
    rows, contexts, force = [], [], []
    for i in range(len(series)):
        h = series[i, :OWN]
        own = native_loc_scale(h)
        rows.append(dict(target=i, run=-1, condition="none", n_context=0, prefix_z5=0.0))
        contexts.append(h)
        force.append((np.nan, np.nan))
        for run in range(runs):
            for cond in conditions:
                kind, scaling = KIND[cond]
                pieces = prefix_pieces(kind, names, data, d, i, run)
                if scaling == "matched":
                    pieces = [match_piece(p, *own) for p in pieces]
                prefix = np.concatenate(pieces).astype(np.float32)
                z = np.abs((prefix - own[0]) / own[1])
                rows.append(dict(target=i, run=run, condition=cond, n_context=len(prefix),
                                 prefix_z5=float(np.mean(z > 5))))
                contexts.append(np.concatenate([prefix, h]))
                force.append(own if scaling == "shared" else (np.nan, np.nan))
    return rows, contexts, np.asarray(force, dtype=np.float64)


def loss_table(name, series, rows, quantiles):
    q_loss, ae, width, stored = [], [], [], []
    i10, i50, i90 = 0, 4, 8                                  # levels 0.1, 0.5, 0.9
    for r, q in zip(rows, quantiles):
        h, y = series[r["target"], :OWN], series[r["target"], OWN:OWN + HORIZON]
        s = own_scale(h)
        q_loss.append(scaled_qloss(q, y, LEVELS9, s).tolist())
        ae.append((np.abs(y - q[i50, :HORIZON]) / s).astype(np.float32).tolist())
        width.append(float(np.mean(q[i90, :HORIZON] - q[i10, :HORIZON]) / s))
        stored.append((q[:, :HORIZON] / s).astype(np.float16).ravel() if r["run"] < QUANTILE_RUNS
                      else np.zeros(0, np.float16))
    cols = {"dataset": [name] * len(rows)}
    for key in ["target", "run", "condition", "n_context"]:
        cols[key] = [r[key] for r in rows]
    cols["prefix_z5"] = pa.array([r["prefix_z5"] for r in rows], type=pa.float32())
    cols["own_std"] = pa.array([float(series[r["target"], :OWN].std()) for r in rows], type=pa.float32())
    cols["qloss9"] = pa.array(q_loss, type=pa.list_(pa.float32()))
    cols["ae50"] = pa.array(ae, type=pa.list_(pa.float32()))
    cols["width80"] = pa.array(width, type=pa.float32())
    cols["quantiles"] = pa.array(stored, type=pa.list_(pa.float16()))
    return pa.table(cols)


def main():
    config = read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    data = load_pool(config.get("window", "first"))
    names = list(data)
    if config.get("datasets"):
        todo = [n for n in names if n in config["datasets"]]
    else:
        todo = names

    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        record.add_data("ta_pool", str(POOL_DIR / "pool.parquet"))
        written, skipped, inputs_done, seconds = 0, 0, 0, 0.0
        for model_name in config["models"]:
            tag = Path(model_name).name
            conditions = [c for c in config["conditions"]
                          if not (KIND[c][1] == "shared" and "timesfm" in model_name.lower())]
            if all((out / tag / "qloss" / f"{file_name(n)}.parquet").exists() for n in todo):
                skipped += len(todo)
                continue
            model = load(model_name, batch_size=config["batch_size"])
            record.add_data(f"model:{tag}", model_name)
            print(f"{model_name}: conditions {conditions}", flush=True)
            for name in todo:
                path = out / tag / "qloss" / f"{file_name(name)}.parquet"
                if path.exists():
                    skipped += 1
                    continue
                d = names.index(name)
                rows, contexts, force = dataset_inputs(names, data, d, conditions, config["runs"])
                t0 = time.time()
                quantiles = model.predict(contexts, HORIZON, force=force if np.isfinite(force).any() else None)
                seconds += time.time() - t0
                inputs_done += len(contexts)
                write_parquet(loss_table(name, data[name], rows, quantiles), path)
                written += 1
                print(f"  {tag} {name:36s} {len(contexts):5d} inputs, "
                      f"{inputs_done / max(seconds, 1e-9):,.0f} inputs/s so far", flush=True)
            record.note(f"seconds:{tag}", round(seconds, 1))
            del model
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{tag}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record.note("files_written", written)
        record.note("files_skipped", skipped)
        record.note("inputs", inputs_done)
    print(f"done: {written} files written, {skipped} already there")


if __name__ == "__main__":
    main()
