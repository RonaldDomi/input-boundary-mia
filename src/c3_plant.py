"""Planted windows at known doses in Chronos-3-mini (docs/c3-plan.md, the known-exposure arm), written 2026-12-18 before
any result. The Chronos-3 version of G1 (src/plant_ts.py): one fine-tune, membership by coin flip inside the same
datasets, so the base checkpoint is each window's exact counterfactual.

Pool: datasets that are certain Chronos-3 non-members (jobs/c3_meta/chronos3_labels.csv) with series long enough for
a 512 + 64 window. From each, up to n_windows windows (2 per series, from the right end, the c3_windows validity rule);
every series is assigned to one dose (0 = held out, 1, 4, 16, 64) by a balanced permutation, and all its windows share
it. A planted window is trained as itself (input 512 values, future 64) dose times (exact copies), in Chronos-3's own
loss (model(context, future_target).loss). Half of every batch is planted (shuffled), half is background: random
512 + 64 windows of Chronos-3 member datasets. One pass, AdamW, learning rate 1e-4, then the final checkpoint.

Output (config "out"): windows.parquet (the c3_windows columns plus dose; side M = planted, N = held out; tag dose<k>),
checkpoints/final (a Chronos3Pipeline directory), run-*.json. Score with src/c3_score.py on windows.parquet.

    CONFIG=jobs/c3_plant.json uv run python src/c3_plant.py
"""

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from chronos import Chronos3Pipeline

import c3_windows as W
from run_record import RunRecord
from ts_data import download, load

L, H = 512, 64


def build(config):
    rows = []
    for name in config["datasets"]:
        S, _ = load(name)
        rng = np.random.default_rng([zlib.crc32(name.encode()), config["group_seed"]])
        per = []
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float64)
            for s in W.right_windows(y, 0, len(y), L, H, 2):
                per.append((j, s, y))
            if len(per) >= config["n_windows"]:
                break
        sids = sorted({j for j, _, _ in per})
        order = rng.permutation(len(sids)); doses = config["doses"]
        dose_of = {sids[k]: doses[r % len(doses)] for r, k in enumerate(order)}
        for j, s, y in per:
            d = dose_of[j]
            r = W.row("c3plant", name, f"{name}/{j}", "M" if d > 0 else "N", f"dose{d}", j, s, y, L, H)
            r["dose"] = int(d); rows.append(r)
        print(f"  {name:24s} {len(per)} windows in {len(sids)} series", flush=True)
    return pd.DataFrame(rows)


def background_pools(names):
    pools = []
    for n in names:
        S, _ = load(n)
        pools.append([np.asarray(y, dtype=np.float32) for y in S if len(y) >= L + H and np.isfinite(y).any()])
    return pools


def sample_background(pools, k, rng):
    past, fut = [], []
    while len(past) < k:
        pool = pools[rng.integers(len(pools))]; y = pool[rng.integers(len(pool))]
        t = int(rng.integers(L, len(y) - H + 1))
        p, f = y[t - L: t], y[t: t + H]
        if np.isfinite(f).sum() < H // 2 or np.isfinite(p).mean() < 0.8:
            continue
        past.append(p); fut.append(f)
    return np.stack(past), np.stack(fut)


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    final = out / "checkpoints" / "final"
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        for n in config["datasets"] + config["background"]:
            record.add_data(n, download(n))
        T = build(config)
        df = T.copy(); df["past"] = df.past.map(list); df["future"] = df.future.map(list)
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out / "windows.parquet")
        print(T.groupby("dose").size().to_string(), flush=True)
        if (final / "config.json").exists():
            print("final checkpoint exists; windows rewritten, training skipped", flush=True)
            return
        P = T[T.dose > 0]
        past = np.repeat(np.stack(P.past.to_list()).astype(np.float32), P.dose.to_numpy(), axis=0)
        fut = np.repeat(np.stack(P.future.to_list()).astype(np.float32), P.dose.to_numpy(), axis=0)
        order = np.random.default_rng(config["seed"]).permutation(len(past))
        half = config["batch_size"] // 2; steps = int(np.ceil(len(past) / half))
        record.note("planted_examples", int(len(past))); record.note("steps", steps)
        print(f"{len(past)} planted examples, {steps} steps of {half} planted + {half} background", flush=True)
        pools = background_pools(config["background"])
        device = os.environ.get("C3_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        pipe = Chronos3Pipeline.from_pretrained(config["model"], device_map=device, dtype=torch.float32)
        model = pipe.model; model.train()
        npatch = int(np.ceil(H / model.chronos_config.output_patch_size))
        opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
        rng = np.random.default_rng(config["seed"] + 1)
        t0, losses = time.time(), []
        for step in range(steps):
            idx = order[step * half: (step + 1) * half]
            bp, bf = sample_background(pools, config["batch_size"] - len(idx), rng)
            ctx = torch.tensor(np.concatenate([past[idx], bp])).to(device)
            tgt = torch.tensor(np.concatenate([fut[idx], bf])).to(device)
            loss = model(context=ctx, future_target=tgt, num_output_patches=npatch).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            losses.append(float(loss.detach()))
            if not np.isfinite(losses[-1]):
                raise SystemExit(f"non-finite loss at step {step}")
            if (step + 1) % 200 == 0:
                print(f"step {step + 1:6d}/{steps}  loss {np.mean(losses[-200:]):.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        model.eval(); final.mkdir(parents=True, exist_ok=True)
        pipe.save_pretrained(final)
        record.note("final_loss", round(float(np.mean(losses[-200:])), 4))
        record.note("train_minutes", round((time.time() - t0) / 60, 1))
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("done")


if __name__ == "__main__":
    main()
