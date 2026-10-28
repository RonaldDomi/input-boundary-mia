"""Controlled contamination on Chronos-2 (Q3): fine-tune on half of the series of a group of datasets, save checkpoints.

The Chronos-2 counterpart of finetune_ts.py (E4), with two additions (docs/quantile-plan.md, section 6):
  series halves  only half of each treated dataset's series is trained on ("train half"): exactly 50 of the 100
                 scored targets' series (seed-0 targets, ts_data.select_targets), and a random half of the others;
  time cut       only the first `cut_frac` of each trained series' values is used, so that scored windows in the
                 last part of a trained series are "trained series, untrained period" (a 2 x 2 design).
The halves are written to <out>/train_half.json (series indices into ts_data.load(name)) before training starts;
the number of training windows drawn from each series is written with every checkpoint (window_counts.json).
Every 500 steps the loss on fixed batches from the train half and from the held-out half is logged.

Training windows: a dataset uniformly, then a series of its train half uniformly, a split point t uniformly in
[64, len_cut - 16], a context of L values before t (L uniform in [context_min, context_max]), the next 64 values as
the future (missing beyond the cut: masked). Loss: Chronos-2's own quantile loss on 4 output patches. AdamW,
gradient clipping 1.0, constant learning rate (checkpoints are doses), dropout as in training (model.train()).

    CONFIG=jobs/q3_train_a.json uv run python src/finetune_q.py

Config keys: out, model, datasets, steps (checkpoint steps, increasing), batch_size, learning_rate, weight_decay,
context_min, context_max, cut_frac, seed. Checkpoints: <out>/checkpoints/step-<n>/ (model weights only, loadable with
codec_q.load_chronos2); the optimizer state for resuming is kept once, in <out>/checkpoints/latest_state.pt.
Resumable: training restarts from the newest checkpoint.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from codec import pick_device
from run_record import RunRecord
from ts_data import CATALOGUE, download, load, select_targets

PRED, MIN_PAST, MIN_FUTURE, PATCH = 64, 64, 16, 16


def read_config():
    return json.loads(Path(os.environ["CONFIG"]).read_text())


def train_halves(datasets, seed, n_targets=100):
    """Per dataset: the series to train on. Exactly half of the scored targets' series (seed-0 targets), plus a
    seeded random half of the remaining series."""
    halves = {}
    for name in datasets:
        series = load(name)[0]
        rng = np.random.default_rng([seed, list(CATALOGUE).index(name)])
        scored = select_targets(name, series, n=n_targets, seed=0).pool_index
        scored_perm = rng.permutation(len(scored))
        chosen = [scored[j] for j in scored_perm[: len(scored) // 2]]
        rest = np.setdiff1d(np.arange(len(series)), scored)
        chosen += list(rest[rng.permutation(len(rest))[: len(rest) // 2]])
        halves[name] = sorted(int(j) for j in chosen)
    return halves


def training_pools(datasets, members, cut_frac):
    """Per dataset: (series index, series cut to its first cut_frac) for the given members, if long enough."""
    pools = {}
    for name in datasets:
        series = load(name)[0]
        pool = []
        for j in members[name]:
            y = series[j][: int(np.floor(cut_frac * len(series[j])))]
            if len(y) >= MIN_PAST + MIN_FUTURE and not np.isnan(y).all():
                pool.append((int(j), y))
        pools[name] = pool
        print(f"  {name:24s} {len(pool):7d} of {len(series)} series usable", flush=True)
    return pools


def sample_batch(pools, names, config, rng, counts=None):
    contexts, futures = [], []
    while len(contexts) < config["batch_size"]:
        name = names[rng.integers(len(names))]
        pool = pools[name]
        j, y = pool[rng.integers(len(pool))]
        t = int(rng.integers(MIN_PAST, len(y) - MIN_FUTURE + 1))
        L = int(rng.integers(config["context_min"], config["context_max"] + 1))
        c, f = y[max(0, t - L): t], y[t: t + PRED]
        if np.isnan(c).all() or np.isnan(f).all():
            continue
        contexts.append(c)
        futures.append(np.concatenate([f, np.full(PRED - len(f), np.nan, dtype=np.float32)]))
        if counts is not None:
            counts.setdefault(name, {}).setdefault(str(j), 0)
            counts[name][str(j)] += 1
    width = -(-max(len(c) for c in contexts) // PATCH) * PATCH
    padded = np.full((len(contexts), width), np.nan, dtype=np.float32)
    for r, c in enumerate(contexts):
        padded[r, width - len(c):] = c
    return torch.tensor(padded), torch.tensor(np.stack(futures))


def main():
    config = read_config()
    out = Path(config["out"])
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        device = pick_device()
        for name in config["datasets"]:
            record.add_data(name, download(name))
        half_path = out / "train_half.json"
        if half_path.exists():
            halves = json.loads(half_path.read_text())
        else:
            halves = train_halves(config["datasets"], config["seed"])
            half_path.write_text(json.dumps(halves))
        cut = config["cut_frac"]
        print("train half:", flush=True)
        pools = training_pools(config["datasets"], halves, cut)
        held = {name: sorted(set(range(len(load(name)[0]))) - set(halves[name])) for name in config["datasets"]}
        print("held-out half (for monitoring only):", flush=True)
        held_pools = training_pools(config["datasets"], held, cut)
        names = list(pools)
        monitor_rng = np.random.default_rng(12345)
        monitor = {"train": [sample_batch(pools, names, config, monitor_rng) for _ in range(4)],
                   "held": [sample_batch(held_pools, names, config, monitor_rng) for _ in range(4)]}

        from chronos import Chronos2Pipeline
        state_path = ckpt_dir / "latest_state.pt"
        state = torch.load(state_path, weights_only=False) if state_path.exists() else None
        start = ckpt_dir / f"step-{state['step']}" if state else config["model"]
        model = Chronos2Pipeline.from_pretrained(str(start), dtype=torch.float32, device_map=device).model
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"])
        step, rng, counts = 0, np.random.default_rng(config["seed"]), {}
        if state:
            optimizer.load_state_dict(state["optimizer"])
            step = state["step"]
            rng.bit_generator.state = state["rng"]
            counts = state.get("counts", {})
            print(f"resumed from step {step}", flush=True)
        n_patches = PRED // model.chronos_config.output_patch_size

        @torch.no_grad()
        def monitor_loss():
            model.eval()
            out_ = {k: float(np.mean([model(context=c.to(device), future_target=f.to(device),
                                            num_output_patches=n_patches).loss.item() for c, f in v]))
                    for k, v in monitor.items()}
            model.train()
            return out_

        t0, losses = time.time(), []
        for target_step in config["steps"]:
            while step < target_step:
                context, future = sample_batch(pools, names, config, rng, counts)
                loss = model(context=context.to(device), future_target=future.to(device),
                             num_output_patches=n_patches).loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                losses.append(loss.item())
                if step % 100 == 0:
                    print(f"step {step:6d}  loss {np.mean(losses[-100:]):.4f}  ({(time.time() - t0) / 60:.1f} min)",
                          flush=True)
                if step % config.get("monitor_every", 500) == 0:
                    m = monitor_loss()
                    print(f"step {step:6d}  monitor: train half {m['train']:.4f}  held-out half {m['held']:.4f}",
                          flush=True)
                    with open(out / "monitor.jsonl", "a") as fh:
                        fh.write(json.dumps({"step": step, **m}) + "\n")
            path = ckpt_dir / f"step-{target_step}"
            if not (path / "model.safetensors").exists():
                model.save_pretrained(path)
                (path / "window_counts.json").write_text(json.dumps(counts))
                torch.save({"optimizer": optimizer.state_dict(), "step": step, "rng": rng.bit_generator.state,
                            "counts": counts}, state_path.with_suffix(".tmp"))
                state_path.with_suffix(".tmp").replace(state_path)
                record.note(f"loss_at_{target_step}", round(float(np.mean(losses[-100:])), 4) if losses else None)
                print(f"saved checkpoint step-{target_step}", flush=True)
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("done")


if __name__ == "__main__":
    main()
