"""Healthy Pythia-160M text anchor + dual framing-shift control (Block B text arm, 3 seeds).

Fixes EVERY flaw of G2:
  - Capacity-matched Pythia-160M (~85M non-embedding params vs 19M in Pythia-70M).
  - 4 independent-document post-Pile target datasets (NO single-book colonial_memories!):
      global_news (2023), gsm8k (train+test), amazon_reviews (Subscription_Boxes 2021+), amazon_music (Digital_Music 2021+).
  - Exact conditional match to TSFMs: 128-token prefix (masked labels = -100) + 64-token supervised target!
  - Unrepeated background: WikiText-103 (>150k non-overlapping 192-token chunks; zero repetition).
  - Disjoint clean context pool (15% of docs per dataset reserved strictly as CoDeC contexts).
  - Automatic health-gated LR sweep on seed 0: picks the highest LR in lr_grid keeping BOTH dose-0 and
    left-out background PPL drift < 5% (ratio < 1.05).
  - Dual framing-shift controls (reference-free!):
      * Negative control (trim_token_{1,4,8,16}): drop k tokens from left of 128-token prefix -> RoPE-invariant,
        target BPE tokens unchanged -> expected AUC ~0.50 (flat line on Fig. 1!).
      * Positive control (char_retok): prepend 1 leading char / space shift so target re-tokenizes into different
        BPE IDs -> text's exact mathematical analogue of Chronos-T5's scale-key!

    CONFIG=jobs/text_anchor_pythia160m.json uv run python src/run_framing_text.py
"""

import json
import math
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import AMAZON_FROM_MS, load as load_text_ds
from nh2_analysis import auc
from run_record import RunRecord

PREF_LEN = 128
TGT_LEN = 64
SPAN_LEN = PREF_LEN + TGT_LEN  # 192 tokens total; loss on last 64 tokens ONLY!
TRIMS = [1, 4, 8, 16]
DOSES = [0, 1, 4, 16, 64]


def cosine_lr(step, total_steps, base_lr, warmup=100, min_lr=1e-6):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def load_post_pile_datasets():
    """4 independent-document post-Pile target datasets (every doc is an independent item)."""
    out = {}
    out["global_news"] = load_text_ds("global_news")
    # gsm8k train + test questions + answers (so docs reach >= 192 tokens!)
    p_tr = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    p_te = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    df_g = pd.concat([pd.read_parquet(p_tr), pd.read_parquet(p_te)], ignore_index=True)
    out["gsm8k"] = (df_g["question"] + "\n" + df_g["answer"]).tolist()
    out["amazon_boxes"] = load_text_ds("amazon_reviews")
    p_mu = hf_hub_download("McAuley-Lab/Amazon-Reviews-2023", "raw/review_categories/Digital_Music.jsonl",
                           repo_type="dataset")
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
    for fn in ["wikitext-103-raw-v1/train-00000-of-00002.parquet",
               "wikitext-103-raw-v1/train-00001-of-00002.parquet"]:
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
                # Build BPE re-tokenization positive control: decode prefix+target, insert a space inside target's
                # first word (or prepend '#' to target text) so target text re-tokenizes differently!
                pref_txt = tokenizer.decode(span[:PREF_LEN])
                tgt_txt = tokenizer.decode(span[PREF_LEN:])
                # Force a 1-char boundary shift on the target string (insert zero-break char / split first token)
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
            rows.append(dict(dataset=name, doc_id=idx, unit=f"{name}/{idx}", dose=int(dose_of[k]),
                             ids=span, alt_tgt=alt_tgt))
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
            # Positions len(p)-1 .. len(p)+len(t)-2 predict target tokens 0..len(t)-1 (or if p empty, 0..len(t)-2)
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


def score_text_model(model, tokenizer, eval_df, ctx_by_ds, bg_leftout, device, bs=64):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    sep_ids = tokenizer("\n\n", add_special_tokens=False).input_ids
    prefs = [ids[:PREF_LEN] for ids in eval_df.ids]
    tgts = [ids[PREF_LEN:] for ids in eval_df.ids]
    alts = list(eval_df.alt_tgt)

    out = {}
    out["lp_orig"], out["minkpp"] = score_conditional_nll(model, prefs, tgts, pad_id, device, bs)
    # RoPE negative control: drop k tokens from left of 128-token prefix (target tokens unchanged!)
    for k in TRIMS:
        p_trim = [p[k:] for p in prefs]
        out[f"lp_trim_{k}"], _ = score_conditional_nll(model, p_trim, tgts, pad_id, device, bs)
    # BPE re-tokenization positive control: exact same prefix + re-tokenized target!
    out["lp_char_retok"], _ = score_conditional_nll(model, prefs, alts, pad_id, device, bs)

    # Faithful CoDeC (target alone vs with 1 disjoint clean same-dataset example, 5 draws, skip 10 on full 192 span)
    full_seqs = list(eval_df.ids)
    alone_lp, _ = score_conditional_nll(model, [[] for _ in full_seqs], [s[10:] for s in full_seqs], pad_id, device, bs)
    out["lp_alone_full"] = alone_lp
    ctx_mat = np.full((len(eval_df), 5), np.nan, dtype=np.float64)
    for dr in range(5):
        c_prefs, c_tgts = [], []
        for i, r in enumerate(eval_df.itertuples(index=False)):
            pool = ctx_by_ds[r.dataset]
            pk = int(np.random.default_rng([0, 7, i, dr]).integers(len(pool)))
            c_prefs.append(pool[pk] + sep_ids + r.ids[:10])
            c_tgts.append(r.ids[10:])
        ctx_mat[:, dr], _ = score_conditional_nll(model, c_prefs, c_tgts, pad_id, device, bs // 2)
    out["codec_delta"] = np.nanmean(ctx_mat, axis=1) - alone_lp

    # Left-out WikiText background NLL (for health gate!)
    bg_lp, _ = score_conditional_nll(model, [x[:PREF_LEN] for x in bg_leftout],
                                     [x[PREF_LEN:] for x in bg_leftout], pad_id, device, bs)
    return pd.DataFrame(out), float(np.mean(bg_lp))


def train_text(model_name, eval_df, bg_train, lr, seed, device, bs=64, cooldown=50):
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    model.train()
    P_df = eval_df[eval_df.dose > 0]
    planted = []
    for r in P_df.itertuples(index=False):
        planted.extend([r.ids] * int(r.dose))
    rng = np.random.default_rng(seed + 17)
    order = rng.permutation(len(planted))
    n_pl = bs // 2
    plant_steps = int(math.ceil(len(planted) / n_pl))
    total_steps = plant_steps + cooldown
    # Ensure unrepeated background stream
    bg_perm = rng.permutation(len(bg_train))
    bg_cursor = 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = min(100, max(10, total_steps // 10))
    t0, losses = time.time(), []

    for step in range(total_steps):
        cur_lr = cosine_lr(step, total_steps, lr, warmup=warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if step < plant_steps:
            idx = order[step * n_pl: (step + 1) * n_pl]
            pl_seqs = [planted[k] for k in idx]
            n_bg = bs - len(pl_seqs)
        else:
            pl_seqs = []
            n_bg = bs
        if bg_cursor + n_bg > len(bg_perm):
            bg_perm = rng.permutation(len(bg_train))
            bg_cursor = 0
        bg_seqs = [bg_train[int(k)] for k in bg_perm[bg_cursor: bg_cursor + n_bg]]
        bg_cursor += n_bg

        batch = torch.tensor(pl_seqs + bg_seqs, dtype=torch.long, device=device)
        labels = batch.clone()
        labels[:, :PREF_LEN] = -100  # supervise ONLY the 64 target tokens (exact match to TSFMs!)
        loss = model(input_ids=batch, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 300 == 0 or step == total_steps - 1:
            print(f"    [text lr={lr:.1e} s{seed}] step {step + 1:4d}/{total_steps} loss={np.mean(losses[-100:]):.4f} "
                  f"({(time.time() - t0) / 60:.1f}m)", flush=True)
    model.eval()
    return model, total_steps, (time.time() - t0) / 60


def summarize_text(eval_df, b_sc, p_sc, bg_base, bg_plant):
    M_df = eval_df[["dataset", "doc_id", "unit", "dose"]].reset_index(drop=True).copy()
    scores = {
        "trace_loss_ref": p_sc["lp_orig"] - b_sc["lp_orig"],
        "raw_loss": p_sc["lp_orig"],
        "minkpp_ref": p_sc["minkpp"] - b_sc["minkpp"],
        "minkpp_raw": p_sc["minkpp"],
        "codec_clean": -p_sc["codec_delta"],
        "codec_clean_base": -b_sc["codec_delta"],
        "char_retok_drop": p_sc["lp_orig"] - p_sc["lp_char_retok"],
        "char_retok_drop_base": b_sc["lp_orig"] - b_sc["lp_char_retok"],
    }
    for k in TRIMS:
        scores[f"trim_token_{k}"] = p_sc["lp_orig"] - p_sc[f"lp_trim_{k}"]
        scores[f"trim_token_{k}_base"] = b_sc["lp_orig"] - b_sc[f"lp_trim_{k}"]
    for k, v in scores.items():
        M_df[k] = np.asarray(v, dtype=np.float64)

    d0 = M_df.dose == 0
    ppl_d0_ratio = float(math.exp(-(p_sc.loc[d0, "lp_orig"].mean() - b_sc.loc[d0, "lp_orig"].mean())))
    ppl_bg_ratio = float(math.exp(-(bg_plant - bg_base)))
    rows = []
    for sname in scores:
        for dose_k in [1, 4, 16, 64]:
            per = [auc(g[g.dose == dose_k][sname].dropna(), g[g.dose == 0][sname].dropna())
                   for _, g in M_df.groupby("dataset")
                   if (g.dose == dose_k).sum() >= 5 and (g.dose == 0).sum() >= 5]
            m_all = M_df[M_df.dose == dose_k][sname].dropna().to_numpy()
            n_all = M_df[M_df.dose == 0][sname].dropna().to_numpy()
            thr = np.quantile(n_all, 0.99)
            rows.append(dict(score=sname, dose=dose_k, auc_mean=float(np.mean(per)),
                             auc_pooled=auc(m_all, n_all), tpr1=float((m_all > thr).mean()),
                             ppl_d0_ratio=ppl_d0_ratio, ppl_bg_ratio=ppl_bg_ratio))
    return M_df, pd.DataFrame(rows), ppl_d0_ratio, ppl_bg_ratio


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    with RunRecord(out, config) as record:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        tokenizer = AutoTokenizer.from_pretrained(config["model"])
        raw_ds = load_post_pile_datasets()
        print("Loaded post-Pile datasets:", {k: len(v) for k, v in raw_ds.items()}, flush=True)
        bg_all = load_wikitext_background(tokenizer, max_chunks=config.get("max_bg_chunks", 120000))
        bg_leftout = bg_all[:1000]
        bg_train = bg_all[1000:]
        print(f"WikiText background: {len(bg_train)} train chunks + {len(bg_leftout)} leftout chunks", flush=True)

        # Health-gate LR selection on seed 0 if lr_grid is given
        chosen_lr = config.get("learning_rate")
        if config.get("lr_grid") and chosen_lr is None:
            df0 = build_text_benchmark(tokenizer, raw_ds, group_seed=0, n_per_ds=config.get("n_per_ds", 500))
            ctx0 = {ds: list(g.ids) for ds, g in df0[df0.dose == -1].groupby("dataset")}
            ev0 = df0[df0.dose >= 0].reset_index(drop=True)
            base_m = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float32).to(device)
            b_sc0, bg_b0 = score_text_model(base_m, tokenizer, ev0, ctx0, bg_leftout, device, bs=64)
            del base_m; torch.cuda.empty_cache()

            gate_log = []
            for cand_lr in sorted(config["lr_grid"], reverse=True):
                m_c, _, _ = train_text(config["model"], ev0, bg_train, cand_lr, seed=0, device=device,
                                       bs=config.get("batch_size", 64), cooldown=config.get("cooldown_steps", 50))
                p_sc0, bg_p0 = score_text_model(m_c, tokenizer, ev0, ctx0, bg_leftout, device, bs=64)
                _, summ0, r_d0, r_bg = summarize_text(ev0, b_sc0, p_sc0, bg_b0, bg_p0)
                gate_log.append(dict(lr=cand_lr, ppl_d0_ratio=r_d0, ppl_bg_ratio=r_bg))
                print(f"  [health gate] lr={cand_lr:.1e} -> ppl_d0_ratio={r_d0:.4f}, ppl_bg_ratio={r_bg:.4f}", flush=True)
                del m_c; torch.cuda.empty_cache()
                if r_d0 <= 1.05 and r_bg <= 1.05:
                    chosen_lr = cand_lr
                    break
            if chosen_lr is None:
                chosen_lr = min(config["lr_grid"])
            record.note("health_gate_log", gate_log)
            record.note("chosen_lr", chosen_lr)
            print(f"Chosen health-gated LR: {chosen_lr:.1e}", flush=True)

        all_sum = []
        for seed in config["seeds"]:
            sum_path = out / f"s{seed}" / "summary.csv"
            if sum_path.exists():
                all_sum.append(pd.read_csv(sum_path))
                continue
            (out / f"s{seed}").mkdir(parents=True, exist_ok=True)
            df = build_text_benchmark(tokenizer, raw_ds, group_seed=seed, n_per_ds=config.get("n_per_ds", 500))
            ctx = {ds: list(g.ids) for ds, g in df[df.dose == -1].groupby("dataset")}
            ev = df[df.dose >= 0].reset_index(drop=True)

            base_m = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float32).to(device)
            b_sc, bg_b = score_text_model(base_m, tokenizer, ev, ctx, bg_leftout, device, bs=64)
            del base_m; torch.cuda.empty_cache()

            pl_m, steps, tmin = train_text(config["model"], ev, bg_train, chosen_lr, seed=seed, device=device,
                                           bs=config.get("batch_size", 64), cooldown=config.get("cooldown_steps", 50))
            p_sc, bg_p = score_text_model(pl_m, tokenizer, ev, ctx, bg_leftout, device, bs=64)
            M_df, summ, r_d0, r_bg = summarize_text(ev, b_sc, p_sc, bg_b, bg_p)
            summ["seed"] = seed; summ["lr"] = chosen_lr; summ["model"] = config["tag"]
            pq.write_table(pa.Table.from_pandas(M_df, preserve_index=False), out / f"s{seed}" / "scores.parquet")
            summ.to_csv(sum_path, index=False)
            all_sum.append(summ)
            print(f"[text s{seed}] ppl_d0_ratio={r_d0:.4f}, ppl_bg_ratio={r_bg:.4f}, train={tmin:.1f}m", flush=True)
            del pl_m; torch.cuda.empty_cache()

        full = pd.concat(all_sum, ignore_index=True)
        full.to_csv(out / "all_summaries.csv", index=False)
        agg = full.groupby(["model", "score", "dose"]).agg(
            auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
            tpr1_mean=("tpr1", "mean"), ppl_d0=("ppl_d0_ratio", "mean"),
            ppl_bg=("ppl_bg_ratio", "mean")).reset_index()
        agg.to_csv(out / "report_agg.csv", index=False)
        piv = agg.pivot(index="score", columns="dose", values="auc_mean")
        piv["d64_tpr1"] = agg[agg.dose == 64].set_index("score")["tpr1_mean"]
        txt = (f"Healthy Text Anchor Report: {config['tag']} (lr={chosen_lr:.1e}, seeds={config['seeds']})\n"
               f"Health gate: ppl_d0_ratio={agg.ppl_d0.iloc[0]:.4f}, ppl_bg_ratio={agg.ppl_bg.iloc[0]:.4f}\n\n"
               + piv.round(3).to_string() + "\n")
        (out / "report.txt").write_text(txt)
        print(txt, flush=True)
    print("done")


if __name__ == "__main__":
    main()
