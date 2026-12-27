"""Fig. 9 measurement: per-token log-probs for every target, run and context size.

For each dataset: select the targets (fixed seed), then for every target score it
once without context and, for each run, with every context size (1-4 examples,
128-8192 characters). Only raw per-token log-probs are saved ("compute once, score
many times"): deltas, scores, Fig. 9a/9b, and also Fig. 3 / 8a come from these files.

    CONFIG=jobs/fig9.json uv run python src/measure_fig9.py

Output, in the config's "out" folder:
    config.json                  the settings; a rerun with different settings stops
    targets/<dataset>.parquet    which pool rows were chosen (row numbers only, no text)
    logprobs/<dataset>/shard-<k>.parquet
                                 one row per (target, run, context size), shard_size targets per file
    run-<time>.json              the run record

Resumable: a shard file that exists is skipped, so a job killed at its time limit is
continued by submitting it again.
"""

import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from codec import build_pairs, load_model, select_targets, target_logprobs
from data import download, load
from run_record import RunRecord

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# settings that may change between a run and its resumption without changing any result
RESUME_FREE = {"batch_tokens", "out"}


def read_config():
    config = json.loads(Path(os.environ.get("CONFIG", "jobs/fig9.json")).read_text())
    if "OUT" in os.environ:   # for local tests: write somewhere other than outputs/
        config["out"] = os.environ["OUT"]
    return config


def check_same_settings(out, config):
    """The first run saves its config; a resumed run must use the same one, or shards would mix settings."""
    path = out / "config.json"
    if not path.exists():
        path.write_text(json.dumps(config, indent=2))
        return
    saved = json.loads(path.read_text())
    changed = {k for k in config.keys() | saved.keys() if k not in RESUME_FREE and config.get(k) != saved.get(k)}
    if changed:
        raise SystemExit(f"{out} was made with other settings ({sorted(changed)}); use a new 'out' folder")


def write_parquet(table, path):
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)   # a killed job never leaves a half-written shard behind


def shard_table(dataset, rows, logprobs, pairs):
    return pa.table({
        "dataset": [dataset] * len(rows),
        "target": [r["target"] for r in rows],
        "run": [r["run"] for r in rows],
        "mode": [r["mode"] for r in rows],
        "size": [r["size"] for r in rows],
        "truncated": [r["truncated"] for r in rows],
        "context_tokens": [len(p) for p, _ in pairs],
        # log-probs of target tokens 1..end, float32 (see codec.target_logprobs)
        "logprobs": pa.array([lp.tolist() for lp in logprobs], type=pa.list_(pa.float32())),
    })


def main():
    config = read_config()
    out = Path(config["out"])
    conditions = [("examples", k) for k in config["examples"]] + [("chars", c) for c in config["chars"]]

    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False   # plain float32, as on the Mac
        tokenizer, model = load_model(config["model"], dtype=DTYPES[config["dtype"]])
        print(f"{config['model']} ({config['dtype']}) on {model.device}", flush=True)

        written, skipped, tokens, seconds = 0, 0, 0, 0.0
        for dataset in config["datasets"]:
            record.add_data(dataset, download(dataset))
            targets = select_targets(tokenizer, load(dataset), n=config["n_targets"], seed=config["target_seed"])
            (out / "targets").mkdir(exist_ok=True)
            write_parquet(pa.table({"target": list(range(len(targets))), "pool_index": targets.pool_index,
                                    "tokens": [len(ids) for ids in targets.ids]}),
                          out / "targets" / f"{dataset}.parquet")

            shard_dir = out / "logprobs" / dataset
            shard_dir.mkdir(parents=True, exist_ok=True)
            size = config["shard_size"]
            n_shards = (len(targets) + size - 1) // size
            for k in range(n_shards):
                path = shard_dir / f"shard-{k:03d}.parquet"
                if path.exists():
                    skipped += 1
                    continue
                indices = range(k * size, min((k + 1) * size, len(targets)))
                rows, pairs = build_pairs(tokenizer, targets, conditions, config["runs"], config["separator"], indices)
                t0 = time.time()
                logprobs = target_logprobs(model, pairs, batch_tokens=config["batch_tokens"])
                seconds += time.time() - t0
                tokens += sum(len(p) + len(t) for p, t in pairs)
                write_parquet(shard_table(dataset, rows, logprobs, pairs), path)
                written += 1
                print(f"{dataset}: shard {k + 1}/{n_shards} ({len(pairs)} pairs), "
                      f"{tokens / max(seconds, 1e-9):,.0f} tokens/s so far", flush=True)

        record.note("shards_written", written)
        record.note("shards_skipped", skipped)
        record.note("tokens", tokens)
        record.note("tokens_per_s", round(tokens / seconds) if seconds else None)
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print(f"done: {written} shards written, {skipped} already there")


if __name__ == "__main__":
    main()
