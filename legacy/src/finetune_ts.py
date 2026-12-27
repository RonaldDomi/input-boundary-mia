"""Controlled contamination (E4): fine-tune Chronos-T5 on a chosen group of datasets, saving checkpoints.

Training windows are drawn the way Chronos's own training script draws them (scripts/training/train.py in
amazon-science/chronos-forecasting): a random series, a random split point with at least 64 values before it
and 64 after it, up to 512 values of history (shorter ones padded on the left), the next 64 values as the
future; tokenized with Chronos's own tokenizer (scale = mean |value| of the history), missing future values
ignored in the loss. Datasets are drawn uniformly, then series uniformly within the dataset. No TSMixup or
synthetic data: this is a direct, strong exposure.

    CONFIG=jobs/e4_group_a.json uv run python src/finetune_ts.py

Config keys: out, model, datasets (the group to train on), steps (checkpoint steps, increasing), batch_size,
learning_rate, seed. Checkpoints go to <out>/checkpoints/step-<n>/ and load with codec_ts.load_model(path).
Resumable: training restarts from the newest saved checkpoint (optimizer state included).
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from chronos import ChronosPipeline

from codec import pick_device
from run_record import RunRecord
from ts_data import CATALOGUE, download, load

CONTEXT, PRED, MIN_PAST = 512, 64, 64


def read_config():
    return json.loads(Path(os.environ["CONFIG"]).read_text())


def training_series(datasets):
    """All series of the group that can give a training window (at least 64 past + 64 future values)."""
    pools = {}
    for name in datasets:
        series = [y for y in load(name)[0] if len(y) >= MIN_PAST + PRED and not np.isnan(y).all()]
        pools[name] = series
        print(f"  {name:24s} {len(series):7d} series for training", flush=True)
    return pools


def sample_batch(pools, names, batch_size, rng):
    past, future = [], []
    while len(past) < batch_size:
        y = pools[names[rng.integers(len(names))]]
        y = y[rng.integers(len(y))]
        t = int(rng.integers(MIN_PAST, len(y) - PRED + 1))
        p = y[max(0, t - CONTEXT): t]
        f = y[t: t + PRED]
        if np.isnan(p).all() or np.isnan(f).all():
            continue
        past.append(np.concatenate([np.full(CONTEXT - len(p), np.nan, dtype=np.float32), p]))
        future.append(f)
    return torch.tensor(np.stack(past)), torch.tensor(np.stack(future))


def save_checkpoint(path, model, optimizer, step, rng_state):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)                         # config.json keeps chronos_config: loadable as Chronos
    torch.save({"optimizer": optimizer.state_dict(), "step": step, "rng": rng_state}, path / "training_state.pt")


def main():
    config = read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        device = pick_device()
        for name in config["datasets"]:
            record.add_data(name, download(name))
        pools = training_series(config["datasets"])
        names = list(pools)

        saved = sorted((int(p.name.split("-")[1]), p) for p in ckpt_dir.glob("step-*") if (p / "training_state.pt").exists())
        start_path = saved[-1][1] if saved else config["model"]
        pipe = ChronosPipeline.from_pretrained(str(start_path), dtype=torch.float32, device_map=device)
        tok, model = pipe.tokenizer, pipe.model.model
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
        step, rng = 0, np.random.default_rng(config["seed"])
        if saved:
            state = torch.load(saved[-1][1] / "training_state.pt", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            step = state["step"]
            rng.bit_generator.state = state["rng"]
            print(f"resumed from step {step}", flush=True)

        t0, losses = time.time(), []
        for target_step in config["steps"]:
            while step < target_step:
                past, future = sample_batch(pools, names, config["batch_size"], rng)
                ids, mask, scale = tok.context_input_transform(past)
                labels, label_mask = tok.label_input_transform(future, scale)
                labels[~label_mask] = -100                       # missing future values: no loss
                loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                losses.append(float(loss))
                if step % 100 == 0:
                    print(f"step {step:6d}  loss {np.mean(losses[-100:]):.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if not (ckpt_dir / f"step-{target_step}" / "training_state.pt").exists():
                save_checkpoint(ckpt_dir / f"step-{target_step}", model, optimizer, step, rng.bit_generator.state)
                record.note(f"loss_at_{target_step}", round(float(np.mean(losses[-100:])), 4) if losses else None)
                print(f"saved checkpoint step-{target_step}", flush=True)
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("done")


if __name__ == "__main__":
    main()
