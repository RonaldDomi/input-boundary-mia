"""Shared text-control dataset loaders, token benchmark builder, and conditional NLL scorer.

Used by src/run_text_clean.py and src/run_visual_probes.py so no active script depends on legacy runners.
"""

import json
import zlib

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from data import AMAZON_FROM_MS, load as load_text_ds
from eval_utils import cosine_lr  # noqa: F401

PREF_LEN = 128
TGT_LEN = 64
SPAN_LEN = PREF_LEN + TGT_LEN  # 192 tokens total; loss on last 64 tokens ONLY!
TRIMS = [1, 4, 8, 16]
DOSES = [0, 1, 4, 16, 64]


def load_post_pile_datasets():
    """4 independent-document post-Pile target datasets (every doc is an independent item)."""
    out = {}
    out["global_news"] = load_text_ds("global_news")
    p_tr = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    p_te = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    df_g = pd.concat([pd.read_parquet(p_tr), pd.read_parquet(p_te)], ignore_index=True)
    out["gsm8k"] = (df_g["question"] + "\n" + df_g["answer"]).tolist()
    out["amazon_boxes"] = load_text_ds("amazon_reviews")
    p_mu = hf_hub_download(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw/review_categories/Digital_Music.jsonl",
        repo_type="dataset",
    )
    mus = []
    with open(p_mu) as f:
        for line in f:
            r = json.loads(line)
            if r.get("timestamp", 0) >= AMAZON_FROM_MS and r.get("text", "").strip():
                mus.append(r["text"])
                if len(mus) >= 15000:
                    break
    out["amazon_music"] = mus
    return out


def load_wikitext_background(tokenizer, max_chunks=120000):
    """Stream WikiText-103 train into >100k non-overlapping 192-token chunks (unrepeated background)."""
    ids_buf, chunks = [], []
    for fn in [
        "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "wikitext-103-raw-v1/train-00001-of-00002.parquet",
    ]:
        p = hf_hub_download("Salesforce/wikitext", fn, repo_type="dataset")
        texts = pd.read_parquet(p)["text"].tolist()
        for t in texts:
            if not t or not t.strip():
                continue
            toks = tokenizer(t, add_special_tokens=False).input_ids
            ids_buf.extend(toks)
            while len(ids_buf) >= SPAN_LEN:
                chunks.append(ids_buf[:SPAN_LEN])
                ids_buf = ids_buf[SPAN_LEN:]
                if len(chunks) >= max_chunks:
                    return chunks
    return chunks


def build_text_benchmark(tokenizer, raw_ds, group_seed=0, n_per_ds=500, ctx_frac=0.15):
    """Select n_per_ds independent docs >= 192 tokens per dataset, split into clean ctx (-1) + doses 0..64."""
    rows = []
    for name, texts in raw_ds.items():
        rng = np.random.default_rng([zlib.crc32(name.encode()), group_seed, 2026])
        order = rng.permutation(len(texts))
        chosen = []
        for idx in order:
            toks = tokenizer(texts[int(idx)], add_special_tokens=False).input_ids
            if len(toks) >= SPAN_LEN:
                span = toks[:SPAN_LEN]
                tgt_txt = tokenizer.decode(span[PREF_LEN:])
                alt_txt = " " + tgt_txt.lstrip() if not tgt_txt.startswith(" ") else tgt_txt[1:]
                alt_tgt = tokenizer(alt_txt, add_special_tokens=False).input_ids[:TGT_LEN]
                if len(alt_tgt) < 16:
                    continue
                chosen.append((int(idx), span, alt_tgt))
                if len(chosen) >= n_per_ds:
                    break
        perm = rng.permutation(len(chosen))
        n_ctx = max(20, int(round(len(chosen) * ctx_frac)))
        ctx_set = set(perm[:n_ctx].tolist())
        eval_idx = perm[n_ctx:]
        dose_of = {int(k): DOSES[r % len(DOSES)] for r, k in enumerate(eval_idx)}
        for k in ctx_set:
            dose_of[int(k)] = -1
        for k, (idx, span, alt_tgt) in enumerate(chosen):
            rows.append(dict(
                dataset=name, doc_id=idx, unit=f"{name}/{idx}",
                dose=int(dose_of[k]), ids=span, alt_tgt=alt_tgt,
            ))
    return pd.DataFrame(rows)


@torch.no_grad()
def score_conditional_nll(model, prefixes, targets, pad_id, device, bs=64):
    """Mean log-prob (and Min-K%++ z) strictly over target tokens predicted after prefix."""
    model.eval()
    lps, mkpps = [], []
    for s in range(0, len(prefixes), bs):
        p_b = prefixes[s: s + bs]
        t_b = targets[s: s + bs]
        seqs = [p + t for p, t in zip(p_b, t_b)]
        w = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), w), pad_id, dtype=torch.long, device=device)
        for r, seq in enumerate(seqs):
            ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        logits = model(input_ids=ids).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        mu = (probs * logp).sum(dim=-1)
        sd = ((probs * (logp - mu.unsqueeze(-1)) ** 2).sum(dim=-1)).sqrt().clamp(min=1e-6)
        for r, (p, t) in enumerate(zip(p_b, t_b)):
            if len(p) > 0:
                pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=device)
                tgt_toks = ids[r, pos + 1]
            else:
                pos = torch.arange(0, len(t) - 1, device=device)
                tgt_toks = ids[r, pos + 1]
            tok_lp = logp[r, pos, tgt_toks]
            tok_z = (tok_lp - mu[r, pos]) / sd[r, pos]
            lps.append(float(tok_lp.mean().cpu()))
            k20 = max(1, int(0.2 * len(tok_z)))
            mkpps.append(float(torch.sort(tok_z).values[:k20].mean().cpu()))
    return np.asarray(lps, dtype=np.float64), np.asarray(mkpps, dtype=np.float64)
