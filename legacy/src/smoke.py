"""GPU smoke test: does everything a real CoDeC job needs work inside a wurm job, and how fast is it?

Checks, in order (the first failure stops the job):
  1. a GPU is visible
  2. every dataset loads offline from the workspace cache
  3. Pythia loads offline and reproduces Fig. 1 (+15.01 on gsm8k, as on the Mac)
  4. throughput on a sample of real Fig. 9 pairs, in float32, TF32 and bf16,
     and how much TF32 / bf16 change the deltas compared with float32
Then it estimates how long the full Fig. 9 job takes. Everything goes into the run record.

Settings come from the environment, with defaults for the GPU (jobs get no arguments):
  MODEL         default EleutherAI/pythia-1.4b
  OUT           default outputs/smoke
  BATCH_TOKENS  default 65536
  PER_DATASET   targets per dataset in the throughput sample, default 8
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from codec import SKIP, build_pairs, delta, load_model, select_targets, target_logprobs, tokenize
from data import DATASETS, download, load
from run_record import RunRecord

MODEL = os.environ.get("MODEL", "EleutherAI/pythia-1.4b")
OUT = os.environ.get("OUT", "outputs/smoke")
BATCH_TOKENS = int(os.environ.get("BATCH_TOKENS", "65536"))
PER_DATASET = int(os.environ.get("PER_DATASET", "8"))

SEPARATOR = "\n\n"
CONDITIONS = [("examples", k) for k in (1, 2, 3, 4)] + [("chars", c) for c in (128, 512, 2048, 8192)]
FULL_TARGETS, FULL_RUNS = 1000, 5   # the full Fig. 9 job
FIG1_GSM8K = 15.01                  # fig1.ipynb, Pythia-1.4B float32


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    config = dict(model=MODEL, batch_tokens=BATCH_TOKENS, per_dataset=PER_DATASET,
                  separator=SEPARATOR, conditions=CONDITIONS)
    with RunRecord(OUT, config) as record:
        # 1. the GPU
        print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(), flush=True)
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} {torch.cuda.get_device_name(i)}, "
                  f"{torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GiB")

        # 2. the data, offline
        pools = {}
        for name in DATASETS:
            record.add_data(name, download(name))
            pools[name] = load(name)
            print(f"  data {name:18s} {len(pools[name]):6d} texts", flush=True)

        # 3. the model, and the Fig. 1 value
        tokenizer, model = load_model(MODEL)
        print(f"model {MODEL} on {model.device}", flush=True)
        q = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet",
                                            repo_type="dataset"))["question"]
        tgt, ctx = tokenize(tokenizer, q[4078]), tokenize(tokenizer, q[2677])
        base, with_ctx = target_logprobs(model, [([], tgt), (ctx + tokenize(tokenizer, " "), tgt)])
        fig1 = round(float((with_ctx - base)[SKIP:].sum()), 2)
        print(f"Fig. 1 gsm8k cumulative: {fig1:+.2f} (Mac: {FIG1_GSM8K:+.2f})", flush=True)
        record.note("fig1_gsm8k", fig1)
        if MODEL == "EleutherAI/pythia-1.4b":
            assert abs(fig1 - FIG1_GSM8K) < 0.05, "the GPU does not reproduce Fig. 1"

        # 4. throughput on a sample of real Fig. 9 pairs (one run, all 8 context sizes)
        pairs, rows = [], []
        for name, pool in pools.items():
            r, p = build_pairs(tokenizer, select_targets(tokenizer, pool, n=PER_DATASET), CONDITIONS, 1, SEPARATOR)
            rows += [dict(dataset=name, **row) for row in r]
            pairs += p
        tokens = sum(len(p) + len(t) for p, t in pairs)
        print(f"sample: {len(pairs)} pairs, {tokens:,} tokens", flush=True)

        speeds, logprobs = {}, {}
        for variant in ["float32", "tf32", "bf16"]:
            torch.backends.cuda.matmul.allow_tf32 = variant == "tf32"
            model.to(torch.bfloat16 if variant == "bf16" else torch.float32)
            target_logprobs(model, pairs[:8], batch_tokens=BATCH_TOKENS)   # warm-up
            sync(model.device)
            t0 = time.time()
            logprobs[variant] = target_logprobs(model, pairs, batch_tokens=BATCH_TOKENS)
            sync(model.device)
            speeds[variant] = tokens / (time.time() - t0)
            print(f"  {variant:8s} {speeds[variant]:10,.0f} tokens/s", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = False

        # how much do TF32 / bf16 move the deltas, and do any flip sign?
        is_base = np.array([row["mode"] == "none" for row in rows])
        base_of = {(row["dataset"], row["target"]): i for i, row in enumerate(rows) if row["mode"] == "none"}
        ctx_idx = np.flatnonzero(~is_base)
        base_idx = [base_of[rows[i]["dataset"], rows[i]["target"]] for i in ctx_idx]
        deltas = {v: np.array([delta(lp[i], lp[b]) for i, b in zip(ctx_idx, base_idx)]) for v, lp in logprobs.items()}
        precision = {}
        for v in ["tf32", "bf16"]:
            diff = np.abs(deltas[v] - deltas["float32"])
            flips = int(np.sum(np.sign(deltas[v]) != np.sign(deltas["float32"])))
            precision[v] = dict(max_abs_delta_change=float(diff.max()), sign_flips=flips, of=len(diff))
            print(f"  {v}: deltas change by up to {diff.max():.4f}, {flips} of {len(diff)} flip sign")

        # the full Fig. 9 job: all datasets, 1000 targets (fewer if the pool is smaller), 5 runs
        per_target_run = sum(len(p) + len(t) for (p, t), row in zip(pairs, rows) if row["mode"] != "none") \
            / (len(pools) * PER_DATASET)
        full_tokens = per_target_run * sum(min(FULL_TARGETS, len(p)) for p in pools.values()) * FULL_RUNS
        hours = {v: full_tokens / s / 3600 for v, s in speeds.items()}
        print(f"full Fig. 9: ~{full_tokens / 1e6:,.0f}M tokens -> "
              + ", ".join(f"{v} {h:.1f} h" for v, h in hours.items()) + " on one GPU")

        record.note("sample_pairs", len(pairs))
        record.note("sample_tokens", tokens)
        record.note("tokens_per_s", {v: round(s) for v, s in speeds.items()})
        record.note("precision_vs_float32", precision)
        record.note("full_fig9_tokens", round(full_tokens))
        record.note("full_fig9_hours_one_gpu", {v: round(h, 2) for v, h in hours.items()})
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("OK")


if __name__ == "__main__":
    main()
