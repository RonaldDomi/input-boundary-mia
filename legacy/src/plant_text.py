"""G2: planted documents at known doses in Pythia (docs/positioning.html), the text side of G1 (src/plant_ts.py).
Written 2026-12-18 before any result.

Pool: datasets published after the Pile, so Pythia never saw them (data.DATASETS marked False). In each, the CoDeC
targets are selected exactly as measure_fig9 does (codec.select_targets, seed, up to n_targets, cut to 512 tokens);
every target is assigned to one dose (0 = held out, 1, 4, 16, 64) by a balanced random permutation (a document is
its own unit, as a series is in G1). A planted target becomes the training sequence of its own token ids (what the
no-context score reads), repeated dose times (exact copies). One fine-tune: the shuffled planted sequences fill half
of every batch, the other half is background, random Pile documents from MIMIR's member file (full_pile), cut to
512 tokens. One pass over the planted sequences, then the final checkpoint (model and tokenizer).

Matching G1: a model of similar size (Pythia-70M vs Chronos-T5-small 46M), the same doses, the same coin-flip
design, half planted / half background, and a learning rate of 10% of the model's pretraining peak (both 1e-3).

Output (config "out"): plan.parquet (dataset, target, pool_index, dose), checkpoints/final/, run-*.json.
Scoring: measure_fig9 with the same datasets, seed and n_targets, on the base model and on checkpoints/final.

    CONFIG=jobs/g2_plant.json uv run python src/plant_text.py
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

from codec import load_model, select_targets, tokenize
from data import download, load
from run_record import RunRecord


def batch_tensors(seqs, pad_id, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for k, s in enumerate(seqs):
        ids[k, :len(s)] = torch.tensor(s); att[k, :len(s)] = 1
    labels = ids.clone(); labels[att == 0] = -100
    return ids.to(device), att.to(device), labels.to(device)


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    final = out / "checkpoints" / "final"
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        tokenizer, model = load_model(config["model"])
        device = model.device
        plan, planted = [], []
        for name in config["datasets"]:
            record.add_data(name, download(name))
            tg = select_targets(tokenizer, load(name), n=config["n_targets"], seed=config["target_seed"])
            rng = np.random.default_rng([zlib.crc32(name.encode()), config["group_seed"]])
            doses = config["doses"]
            order = rng.permutation(len(tg))
            dose_of = {int(i): doses[r % len(doses)] for r, i in enumerate(order)}
            for i in range(len(tg)):
                plan.append(dict(dataset=name, target=i, pool_index=int(tg.pool_index[i]), dose=int(dose_of[i])))
                planted += [tg.ids[i]] * dose_of[i]
            print(f"  {name:20s} targets per dose " + str({d: sum(1 for i in dose_of if dose_of[i] == d) for d in doses}), flush=True)
        pq.write_table(pa.Table.from_pylist(plan), out / "plan.parquet")
        if (final / "config.json").exists():
            print("final checkpoint exists; plan rewritten, training skipped", flush=True)
            return
        record.add_data(config["background"], download(config["background"]))
        bg = [t for t in (tokenize(tokenizer, x)[:512] for x in load(config["background"])) if len(t) >= 12]
        half = config["batch_size"] // 2
        order = np.random.default_rng(config["seed"]).permutation(len(planted))
        steps = int(np.ceil(len(planted) / half))
        record.note("planted_sequences", len(planted)); record.note("steps", steps); record.note("background_docs", len(bg))
        print(f"{len(planted)} planted sequences, {steps} steps of {half} planted + {half} background "
              f"({len(bg)} background documents)", flush=True)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
        rng = np.random.default_rng(config["seed"] + 1)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        t0, losses = time.time(), []
        for step in range(steps):
            seqs = [planted[k] for k in order[step * half: (step + 1) * half]]
            seqs += [bg[k] for k in rng.integers(0, len(bg), config["batch_size"] - len(seqs))]
            ids, att, labels = batch_tensors(seqs, pad, device)
            loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step + 1) % 200 == 0:
                print(f"step {step + 1:6d}/{steps}  loss {np.mean(losses[-200:]):.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        final.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(final); tokenizer.save_pretrained(final)
        record.note("final_loss", round(float(np.mean(losses[-200:])), 4))
        record.note("train_minutes", round((time.time() - t0) / 60, 1))
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("done")


if __name__ == "__main__":
    main()
