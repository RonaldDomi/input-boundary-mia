"""How Chronos-T5 processes context (E5): attention, representation and prediction changes, per window.

For each target (seed-0 targets of every dataset, a subset of n_targets), score it without context and with each
condition in front, and record per window (no raw attentions are stored):
  ctx_attn[l]        decoder cross-attention mass on context positions, layer l (mean over heads and future steps)
  ctx_share          the share of encoder positions that are context (the attention mass if attention were uniform)
  eos_attn[l]        decoder cross-attention mass on the final end-of-sequence token, layer l
  enc_ctx_attn[l]    encoder self-attention mass from own-history positions to context positions, layer l
  repr_cos           cosine similarity of the encoder's final states at own-history positions, with vs without context
  kl, entropy        mean KL(p_with || p_without) of the predicted bin distributions, and mean entropy of p_with
  copy_gain          change in log-prob of the "copy token" (the bin that followed the context stretch most similar to
                     the target's last 8 tokens) caused by the context; copy_hit = share of steps where that copy
                     token is the true token
  logprob            mean log-prob of the true future (as in measure_ts)
Conditions: same (other series of the same dataset) and noise (that context replaced by matched noise), 384 values.

    CONFIG=jobs/e5_mechanism.json uv run python src/mechanism_ts.py
Output: <out>/<model>/<dataset>.parquet, one row per window; run-<time>.json. Resumable per file.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoModelForSeq2SeqLM

from codec_ts import context_order, encoder_input, future_labels, load_model, pick_device, values_context
from run_record import RunRecord
from ts_data import CATALOGUE, download, load, select_targets

COPY_K = 8   # length of the stretch matched for the copy score


def pieces_for(kind, name, tg, i, run):
    order = context_order(len(tg), i, run)
    real = values_context(tg, order, 384)
    if kind == "same":
        return real
    rng = np.random.default_rng([list(CATALOGUE).index(name), i, run])
    return [rng.normal(np.nanmean(p), np.nanstd(p) + 1e-6, len(p)).astype(np.float32) for p in real]


def copy_tokens(ids, n_ctx, labels):
    """For each future step t: the token that followed the context stretch most similar to the target's last
    COPY_K tokens before step t (own history end + true future so far). Similarity = mean |bin difference|."""
    ctx = ids[:n_ctx].astype(np.int64)
    seq = np.concatenate([ids[n_ctx:-1], labels]).astype(np.int64)    # own history + future (no end token)
    own = len(ids) - 1 - n_ctx
    if len(ctx) <= COPY_K:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(ctx[:-1], COPY_K)   # stretches that have a next token
    out = []
    for t in range(len(labels)):
        query = seq[own + t - COPY_K: own + t]
        j = int(np.argmin(np.abs(windows - query).mean(axis=1)))
        out.append(ctx[j + COPY_K])
    return np.array(out)


@torch.no_grad()
def run_window(model, ids, mask, labels, base_lp=None, base_logp=None, base_enc=None, n_ctx=0):
    device = model.device
    out = model(input_ids=torch.tensor(ids)[None].to(device), attention_mask=torch.tensor(mask)[None].to(device),
                labels=torch.tensor(labels)[None].to(device), output_attentions=True)
    logp = torch.log_softmax(out.logits.float(), -1)[0]                     # (steps, vocab)
    lab = torch.tensor(labels, device=device)
    row = {"logprob": float(logp.gather(-1, lab[:, None]).mean())}
    enc = out.encoder_last_hidden_state[0]
    if n_ctx == 0:
        return row, logp, enc
    own = slice(n_ctx, len(ids))
    row["ctx_share"] = n_ctx / len(ids)
    row["ctx_attn"] = [float(a[0, :, :, :n_ctx].sum(-1).mean()) for a in out.cross_attentions]
    row["eos_attn"] = [float(a[0, :, :, -1].mean()) for a in out.cross_attentions]       # the final end token
    row["enc_ctx_attn"] = [float(a[0, :, own, :n_ctx].sum(-1).mean()) for a in out.encoder_attentions]
    row["repr_cos"] = float(torch.nn.functional.cosine_similarity(enc[own], base_enc, dim=-1).mean())
    p = logp.exp()
    row["kl"] = float((p * (logp - base_logp)).sum(-1).mean())
    row["entropy"] = float(-(p * logp).sum(-1).mean())
    copies = copy_tokens(ids, n_ctx, labels)
    if copies is not None:
        c = torch.tensor(copies, device=device)
        row["copy_gain"] = float((logp.gather(-1, c[:, None]) - base_logp.gather(-1, c[:, None])).mean())
        row["copy_hit"] = float((copies == labels).mean())
    return row, logp, enc


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in config["datasets"]:
            record.add_data(name, download(name))
        for tag, model_name in config["models"].items():      # {label: model name or checkpoint path}
            tok, _ = load_model(model_name, device="cpu")
            # attention weights are only returned by the "eager" attention implementation: load T5 with it directly
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float32, attn_implementation="eager")
            model = model.to(pick_device()).eval()
            t0 = time.time()
            for name in config["datasets"]:
                path = out / tag / f"{name}.parquet"
                if path.exists():
                    continue
                tg = select_targets(name, load(name)[0], n=100)          # the same targets as everywhere else
                rows = []
                for i in range(min(config["n_targets"], len(tg))):
                    ids0, mask0, scale, _, _ = encoder_input(tok, tg.history[i], [])
                    labels = future_labels(tok, tg.future[i], scale)
                    base_row, base_logp, base_enc = run_window(model, ids0, mask0, labels)
                    rows.append(dict(dataset=name, target=i, run=-1, condition="none", **base_row))
                    for run in range(config["runs"]):
                        for kind in config["conditions"]:
                            pieces = pieces_for(kind, name, tg, i, run)
                            ids, mask, _, n_ctx, _ = encoder_input(tok, tg.history[i], pieces)
                            n_front = len(ids) - len(ids0)                  # context tokens in front (same scale)
                            row, _, _ = run_window(model, ids, mask, labels, base_logp=base_logp,
                                                   base_enc=base_enc, n_ctx=n_front)
                            rows.append(dict(dataset=name, target=i, run=run, condition=kind, **row))
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_parquet(path)
                print(f"{tag} {name:24s} {len(rows):5d} windows ({(time.time() - t0) / 60:.1f} min)", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("done")


if __name__ == "__main__":
    main()
