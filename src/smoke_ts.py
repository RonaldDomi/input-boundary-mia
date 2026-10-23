"""GPU smoke test for CoDeC on Chronos-T5: does everything the time-series jobs need work inside a wurm job?

Checks, in order (the first failure stops the job):
  1. a GPU is visible
  2. every time-series dataset loads offline from the workspace cache
  3. Chronos-T5-small reproduces the Mac's numbers (jobs/ref/ts_smoke_small.parquet: first test, run -1 and 0,
     three datasets, 100 targets each) up to float rounding
  4. every Chronos-T5 size loads offline; throughput (windows/s) at two batch sizes, and peak GPU memory
Everything goes into the run record (outputs/ts_smoke/run-*.json).
"""

import os
import time

import numpy as np
import pandas as pd
import torch

from codec_ts import build_pairs, future_logprobs, load_model
from run_record import RunRecord
from ts_data import CATALOGUE, download, load, select_targets

OUT = os.environ.get("OUT", "outputs/ts_smoke")
REF = "jobs/ref/ts_smoke_small.parquet"
SIZES = os.environ.get("SIZES", "tiny,mini,small,base,large").split(",")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    with RunRecord(OUT, {"ref": REF, "sizes": SIZES}) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        # 1. the GPU
        print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(), flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} {torch.cuda.get_device_name(i)}", flush=True)

        # 2. the data, offline
        targets = {}
        for name in CATALOGUE:
            record.add_data(name, download(name))
            series, step = load(name)
            if name in ("m4_hourly", "traffic", "nn5_daily"):
                targets[name] = select_targets(name, series, n=100)
            print(f"  data {name:24s} {len(series):7d} series, step {step}", flush=True)

        # 3. the Mac's numbers, on the GPU
        ref = pd.read_parquet(REF)
        tok, small = load_model("amazon/chronos-t5-small")
        worst = 0.0
        for name, tg in targets.items():
            rows, pairs = build_pairs(tok, tg, [("values", 384)], runs=1)
            lps = future_logprobs(small, pairs, batch_size=64)
            got = {(r["target"], r["run"]): lp for r, lp in zip(rows, lps)}
            for _, r in ref[ref["dataset"] == name].iterrows():
                worst = max(worst, float(np.abs(got[(r["target"], r["run"])] - np.asarray(r["logprobs"])).max()))
        print(f"largest difference to the Mac's log-probs: {worst:.2e}", flush=True)
        record.note("max_abs_diff_vs_mac", worst)
        assert worst < 1e-2, "the GPU does not reproduce the Mac's numbers"

        # 4. every size: loads offline, throughput, memory
        rows, pairs = build_pairs(tok, targets["traffic"], [("values", 384)], runs=5)   # 600 full-length windows
        speeds = {}
        for size in SIZES:
            name = f"amazon/chronos-t5-{size}"
            _, model = load_model(name)
            record.add_data(f"model:{size}", name)
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            for batch in (64, 256):
                future_logprobs(model, pairs[:batch], batch_size=batch)   # warm-up
                sync()
                t0 = time.time()
                future_logprobs(model, pairs, batch_size=batch)
                sync()
                speeds[f"{size}@{batch}"] = round(len(pairs) / (time.time() - t0), 1)
                print(f"  {size:5s} batch {batch:3d}: {speeds[f'{size}@{batch}']:8.1f} windows/s", flush=True)
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{size}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        record.note("windows_per_s", speeds)
    print("OK")


if __name__ == "__main__":
    main()
