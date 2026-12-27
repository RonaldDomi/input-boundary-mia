"""IR1, instance recovery (docs/checks-plan.md, counterparts row 19): can Chronos fill in the hidden part of a datapoint
it was trained on better than it fills in other windows of the same dataset?

Datapoints and targets as NH2 (measure_nohist: the series' held-out tail H cut, the first 64 values skipped, 512-value
pieces, a target's first 64 values observed and not constant; target seed and cap from the config, so with seed 2 the
targets are the first n_targets of NH2's targets). For each target datapoint of length L and each context length c in
the config: the visible part is the datapoint's first c values, the hidden part the rest (at least 64 values, else that
c is skipped for the target). The model fills in the hidden part by its own autoregressive rollout:
ChronosPipeline.predict(visible, prediction_length = L - c, num_samples = S) predicts 64 values at a time, appends the
median of its samples to the context and continues, so after the first chunk it conditions on its own output; the
context the tokenizer reads is the last 512 values, so for c = 256 the original is gone after four chunks. The original
hidden values are never shown. Stored per target and c: the median, 10th and 90th percentile paths over the S samples,
the true hidden values, and the indices of D distractor windows of the same dataset (other series, and the same series
at least 512 values away) whose values the analysis re-reads from the data cache. The analysis (notebook) ranks the
fill-in against the true hidden part and the distractors' hidden parts.

Batches: targets of one dataset with the same (c, L) are predicted together (one prediction_length per call); the torch
seed is fixed per (dataset, target seed, c, L, batch), so a run reproduces exactly.

    CONFIG=jobs/ir1_small.json uv run python src/measure_recovery.py

Output, in the config's "out" folder: config.json, <model>/seed<s>/targets/<dataset>.parquet (as NH2),
<model>/seed<s>/recovery/<dataset>.parquet (one row per target and c), run-<time>.json. Resumable per dataset.
"""

import time
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from chronos import ChronosPipeline

from codec import pick_device
from measure_nohist import PIECE, datapoints, read_config, select_datapoints, trained_series
from measure_ts import check_same_settings, write_parquet
from run_record import RunRecord
from ts_data import download

MIN_HIDDEN = 64          # the hidden part must be at least one prediction chunk


def distractors(dps, j0, s0, L, D, rng):
    """Indices of up to D datapoints of other series with length >= L (other), and of up to D datapoints of the same
    series at least PIECE values away with length >= L (same); each as [(series, start, length)]."""
    other = [d for d in dps if d[0] != j0 and d[2] >= L]
    same = [d for d in dps if d[0] == j0 and abs(d[1] - s0) >= PIECE and d[2] >= L]
    pick = lambda c: [c[k] for k in rng.permutation(len(c))[:D]] if c else []
    return pick(other), pick(same)


def fill_in(pipe, contexts, horizon, num_samples, seed, quantiles):
    """Median and quantile paths of the rollout for a batch of equal-length contexts: arrays (B, len(quantiles), H)."""
    torch.manual_seed(seed)
    with torch.no_grad():
        samples = pipe.predict([torch.tensor(x) for x in contexts], prediction_length=horizon,
                               num_samples=num_samples, limit_prediction_length=False)      # (B, S, H) on cpu
    return torch.quantile(samples.float(), torch.tensor(quantiles), dim=1).permute(1, 0, 2).numpy()


def dataset_rows(pipe, config, name, series, dps, tg, seed, record_seconds):
    """One row per target and context length; the model is called in batches of equal (c, L)."""
    D, S, B = config["distractors"], config["num_samples"], config["batch_size"]
    quantiles = config.get("quantiles", [0.5, 0.1, 0.9])
    jobs = {}
    for i in range(len(tg)):
        L = tg.length[i]
        for c in config["contexts"]:
            if L - c >= MIN_HIDDEN:
                jobs.setdefault((c, L), []).append(i)
    rows = []
    for (c, L), idx in sorted(jobs.items()):
        for b in range(0, len(idx), B):
            batch = idx[b: b + B]
            ctx = [series[tg.pool_index[i]][tg.start[i]: tg.start[i] + c] for i in batch]
            bseed = zlib.crc32(f"{name}|{seed}|{c}|{L}|{b // B}".encode())
            t0 = time.time()
            paths = fill_in(pipe, ctx, L - c, S, bseed, quantiles)
            record_seconds[0] += time.time() - t0
            for k, i in enumerate(batch):
                j, s = tg.pool_index[i], tg.start[i]
                y = series[j][s: s + L]
                vis, hid = y[:c], y[c:]
                other, same = distractors(dps, j, s, L, D, np.random.default_rng([zlib.crc32(name.encode()), seed, i, c]))
                rows.append(dict(target=i, pool_index=int(j), start=int(s), datapoint_len=int(L), context_len=int(c),
                                 hidden_len=int(L - c), batch_seed=int(bseed),
                                 vis_mean_abs=float(np.nanmean(np.abs(vis))) if np.isfinite(vis).any() else 1.0,
                                 vis_std=float(np.nanstd(vis)) if np.isfinite(vis).any() else 0.0,
                                 vis_nan_share=float(np.isnan(vis).mean()), hidden_nan_share=float(np.isnan(hid).mean()),
                                 hidden_true=hid.astype(np.float32).tolist(),
                                 **{f"path_q{int(round(q * 100)):02d}": paths[k, m].astype(np.float32).tolist()
                                    for m, q in enumerate(quantiles)},
                                 other_pool=[int(d[0]) for d in other], other_start=[int(d[1]) for d in other],
                                 other_len=[int(d[2]) for d in other],
                                 same_start=[int(d[1]) for d in same], same_len=[int(d[2]) for d in same]))
    return rows


def main():
    config = read_config()
    config.setdefault("contexts", [256, 128, 64])
    config.setdefault("num_samples", 20)
    config.setdefault("distractors", 10)
    config.setdefault("batch_size", 32)
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in config["datasets"]:
            record.add_data(name, download(name))
        written, skipped, calls, seconds = 0, 0, 0, [0.0]
        for model_name in config["models"]:
            p = Path(model_name)
            tag = f"{p.parent.parent.name}_{p.name}" if p.exists() else p.name
            pipe = ChronosPipeline.from_pretrained(model_name, dtype=torch.float32, device_map=pick_device())
            pipe.model.eval()
            record.add_data(f"model:{tag}", model_name)
            print(f"{model_name} on {pipe.model.device}", flush=True)
            for seed in config["target_seeds"]:
                base = out / tag / f"seed{seed}"
                for name in config["datasets"]:
                    path = base / "recovery" / f"{name}.parquet"
                    if path.exists():
                        skipped += 1
                        continue
                    series = trained_series(name)
                    dps = datapoints(series)
                    tg = select_datapoints(series, dps, config["n_targets"], seed)
                    if len(tg) == 0:
                        print(f"  {name}: no targets", flush=True)
                        continue
                    rows = dataset_rows(pipe, config, name, series, dps, tg, seed, seconds)
                    calls += len(rows)
                    write_parquet(pa.table({"target": list(range(len(tg))), "pool_index": tg.pool_index,
                                            "start": tg.start, "datapoint_len": tg.length}),
                                  base / "targets" / f"{name}.parquet")
                    write_parquet(pa.Table.from_pylist(rows), path)
                    written += 1
                    print(f"  {tag} seed{seed} {name:24s} {len(tg):4d} targets, {len(rows):5d} fill-ins, "
                          f"{calls / max(seconds[0], 1e-9):,.1f} fill-ins/s so far", flush=True)
            del pipe
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{tag}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record.note("files_written", written)
        record.note("files_skipped", skipped)
        record.note("fill_ins", calls)
        record.note("fill_ins_per_s", round(calls / seconds[0], 2) if seconds[0] else None)
    print(f"done: {written} files written, {skipped} already there")


if __name__ == "__main__":
    main()
