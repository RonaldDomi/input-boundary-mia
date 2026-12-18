"""G1: planted series at known doses in Chronos-T5 (docs/positioning.html), written 2026-12-18 before any result.

Membership is decided by coin flip inside the same datasets, so members and non-members are the same kind of data
on the same model. For each planted dataset (Chronos-T5 non-members), the NH2 targets are selected exactly as
measure_nohist does (seed, up to n_targets datapoints); every series that holds a target is assigned to one dose
(0 = held out, 1, 4, 16, 64) by a balanced random permutation, so all targets of one series share a dose and no
held-out target has a planted sibling in its series.

A planted target t at datapoint start s of series y becomes the Chronos training example
    past = y[s-512 : s] (left-padded with missing values),  future = y[s : s+64]
repeated dose times (exact copies). One fine-tune: the shuffled planted examples fill half of every batch; the
other half is background, random windows of Chronos-T5 member datasets drawn as Chronos's training script draws
them (as src/finetune_ts.py). One pass over the planted examples, then the final checkpoint.

Output (config "out"): plan.parquet (dataset, target, pool_index, start, dose), checkpoints/final/, run-*.json.
Scoring: measure_nohist with the same datasets, seed and n_targets on the base model and on checkpoints/final.

    CONFIG=jobs/g1_plant.json uv run python src/plant_ts.py
"""

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from chronos import ChronosPipeline

import measure_nohist as M
from codec import pick_device
from finetune_ts import sample_batch, training_series
from run_record import RunRecord
from ts_data import download

CONTEXT, PRED = 512, 64


def plan_dataset(name, n_targets, seed, doses, group_seed):
    series = M.trained_series(name)
    tg = M.select_datapoints(series, M.datapoints(series), n_targets, seed)
    sids = sorted(set(tg.pool_index))
    rng = np.random.default_rng([zlib.crc32(name.encode()), group_seed])
    order = rng.permutation(len(sids))
    dose_of = {sids[k]: doses[r % len(doses)] for r, k in enumerate(order)}
    rows = [dict(dataset=name, target=i, pool_index=int(j), start=int(s), dose=int(dose_of[j]))
            for i, (j, s, _) in enumerate(tg.chosen)]
    return series, rows


def planted_examples(series_of, plan):
    past, future, ref = [], [], []
    for r in plan:
        if r["dose"] == 0:
            continue
        y = series_of[r["dataset"]][r["pool_index"]]
        s = r["start"]
        p = y[max(0, s - CONTEXT): s]
        p = np.concatenate([np.full(CONTEXT - len(p), np.nan, dtype=np.float32), p]).astype(np.float32)
        f = y[s: s + PRED].astype(np.float32)
        for _ in range(r["dose"]):
            past.append(p); future.append(f); ref.append((r["dataset"], r["target"]))
    return np.stack(past), np.stack(future), ref


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    final = out / "checkpoints" / "final"
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in config["datasets"] + config["background"]:
            record.add_data(name, download(name))
        series_of, plan = {}, []
        for name in config["datasets"]:
            series_of[name], rows = plan_dataset(name, config["n_targets"], config["target_seed"], config["doses"],
                                                 config["group_seed"])
            plan += rows
            counts = {d: sum(1 for r in rows if r["dose"] == d) for d in config["doses"]}
            print(f"  {name:24s} targets per dose {counts}", flush=True)
        pq.write_table(pa.Table.from_pylist(plan), out / "plan.parquet")
        if (final / "config.json").exists():
            print("final checkpoint exists; plan rewritten, training skipped", flush=True)
            return
        past, future, _ = planted_examples(series_of, plan)
        n_plant = len(past)
        order = np.random.default_rng(config["seed"]).permutation(n_plant)
        half = config["batch_size"] // 2
        steps = int(np.ceil(n_plant / half))
        record.note("planted_examples", n_plant)
        record.note("steps", steps)
        print(f"{n_plant} planted examples, {steps} steps of {half} planted + {half} background", flush=True)

        pools = training_series(config["background"])
        names = list(pools)
        device = pick_device()
        pipe = ChronosPipeline.from_pretrained(config["model"], dtype=torch.float32, device_map=device)
        tok, model = pipe.tokenizer, pipe.model.model
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
        rng = np.random.default_rng(config["seed"] + 1)
        t0, losses = time.time(), []
        for step in range(steps):
            idx = order[step * half: (step + 1) * half]
            bp, bf = sample_batch(pools, names, config["batch_size"] - len(idx), rng)
            p = torch.cat([torch.tensor(past[idx]), bp]); f = torch.cat([torch.tensor(future[idx]), bf])
            ids, mask, scale = tok.context_input_transform(p)
            labels, label_mask = tok.label_input_transform(f, scale)
            labels[~label_mask] = -100
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss))
            if (step + 1) % 200 == 0:
                print(f"step {step + 1:6d}/{steps}  loss {np.mean(losses[-200:]):.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        final.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(final)
        record.note("final_loss", round(float(np.mean(losses[-200:])), 4))
        record.note("train_minutes", round((time.time() - t0) / 60, 1))
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("done")


if __name__ == "__main__":
    main()
