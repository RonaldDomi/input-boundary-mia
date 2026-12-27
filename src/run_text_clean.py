"""Wave B — Clean Dual-LLM Text Control (BOS-Protected Sink Isolation + True BPE-Dropout + Mosaic Memory Crop Arm).

Fixes every audit finding on the text anchor:
  1. Prepends explicit BOS token (<|endoftext|>) to every training & evaluation sequence, AND evaluates
     BOTH trim_keep_bos (drops tokens 1..k, keeping BOS at pos 0 -> exact RoPE shift invariance!) AND
     trim_drop_bos (drops BOS + tokens -> reproduces the position-0 attention sink artifact transparently).
  2. Evaluates true BPE-dropout positive control (~50% multi-char target tokens split into valid UTF-8
     sub-tokens, matching Chronos-T5's scale-bin flip rate!).
  3. Includes a text random-crop training arm (arm="crop", sampling shifted document windows d ~ Unif[-63..+63]
     with equal expected token exposure) to directly measure Shilov et al. (2024) Mosaic Memory alongside
     TSFM crop erasure on the exact same testbed!
  4. Strict <5% PPL health gate on seed 0 (both dose-0 non-members AND left-out WikiText background).

    CONFIG=jobs/text_control_pythia160m.json uv run python src/run_text_clean.py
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
from transformers import AutoModelForCausalLM, AutoTokenizer

import text_utils as FT
from eval_utils import auc
from run_record import RunRecord

PREF_LEN = 128
TGT_LEN = 64
SPAN_LEN = PREF_LEN + TGT_LEN  # 192 content tokens (+ 1 BOS token prepended -> 193)
MARGIN = 64                    # extra left/right tokens for text random-crop arm!
TRIMS = [1, 4, 8, 16]
DOSES = [0, 1, 4, 16, 64]


def _bpe_split(tokenizer, tok_ids, flip_frac=0.5, rng=None):
    out, changed = [], 0
    for tid in tok_ids:
        s = tokenizer.decode([tid])
        if len(s) >= 3 and rng.random() < flip_frac:
            mid = len(s) // 2
            sub = tokenizer(s[:mid], add_special_tokens=False).input_ids + tokenizer(s[mid:], add_special_tokens=False).input_ids
            if sub and sub != [tid]:
                out.extend(sub)
                changed += 1
                continue
        out.append(tid)
    return out, 100.0 * changed / max(len(tok_ids), 1)


def build_text_benchmark_with_margin(tokenizer, raw_ds, group_seed=0, n_per_ds=500, ctx_frac=0.15):
    """Select n_per_ds independent docs >= SPAN_LEN (192 tokens) per dataset (matching run_framing_text.py).
    Stores up to SPAN_LEN + MARGIN tokens when available so random packed-stream crops work on every doc."""
    rows = []
    for name, texts in raw_ds.items():
        rng = np.random.default_rng([zlib.crc32(name.encode()), group_seed, 20261])
        order = rng.permutation(len(texts))
        chosen, seen_prefixes = [], set()
        for idx in order:
            txt = texts[int(idx)]
            # Deduplicate near-identical documents before splitting across doses
            sig = " ".join(txt[:200].split()).lower()
            if sig in seen_prefixes:
                continue
            toks = tokenizer(txt, add_special_tokens=False).input_ids
            if len(toks) >= SPAN_LEN:
                seen_prefixes.add(sig)
                full = toks[:SPAN_LEN + MARGIN]
                span = toks[:SPAN_LEN]
                alt_tgt, chg = _bpe_split(tokenizer, span[PREF_LEN:], flip_frac=0.55, rng=rng)
                chosen.append((int(idx), full, span, alt_tgt, chg))
                if len(chosen) >= n_per_ds:
                    break
        perm = rng.permutation(len(chosen))
        n_ctx = max(20, int(round(len(chosen) * ctx_frac)))
        ctx_set = set(perm[:n_ctx].tolist())
        eval_idx = perm[n_ctx:]
        dose_of = {int(k): DOSES[r % len(DOSES)] for r, k in enumerate(eval_idx)}
        for k in ctx_set:
            dose_of[int(k)] = -1
        for k, (idx, full, span, alt_tgt, chg) in enumerate(chosen):
            rows.append(dict(dataset=name, doc_id=idx, unit=f"{name}/{idx}", dose=int(dose_of[k]),
                             full_ids=full, ids=span, alt_tgt=alt_tgt, bpe_chg=float(chg)))
    return pd.DataFrame(rows)


def train_text_arm(model_name, eval_df, bg_train, bos_id, arm, lr, seed, device, bs=64, eff_bs=64, cooldown=50):
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    model.train()
    P_df = eval_df[eval_df.dose > 0]
    rng = np.random.default_rng(seed + 17)
    planted = []
    for r in P_df.itertuples(index=False):
        d = int(r.dose)
        if arm == "exact":
            seq = [bos_id] + list(r.ids)
            planted.extend([seq] * d)
        elif arm == "crop":
            # Realistic packed-stream random crop (Shilov et al. 2024 Mosaic Memory counterpart!):
            # Shift window by delta ~ Unif[-63..+63] (equal expected target-token exposure: round(d*127/64) draws),
            # padding left/right with random WikiText stream tokens when shifting past doc boundaries.
            n_draws = int(round(d * 127.0 / 64.0))
            full = list(r.full_ids)
            for delta in rng.integers(-63, 64, size=n_draws):
                delta = int(delta)
                bg_pad = list(bg_train[int(rng.integers(len(bg_train)))])
                if delta < 0:
                    k_left = -delta
                    win = bg_pad[:k_left] + full[:SPAN_LEN - k_left]
                else:
                    chunk = full[delta: delta + SPAN_LEN]
                    if len(chunk) < SPAN_LEN:
                        chunk = chunk + bg_pad[:SPAN_LEN - len(chunk)]
                    win = chunk
                planted.append([bos_id] + win[:SPAN_LEN])
        else:
            raise ValueError(arm)

    grad_accum = max(1, int(round(eff_bs / bs)))
    step_bs = bs * grad_accum
    order = rng.permutation(len(planted))
    n_pl = step_bs // 2
    plant_steps = int(math.ceil(len(planted) / n_pl))
    total_steps = plant_steps + cooldown
    bg_perm = rng.permutation(len(bg_train))
    bg_cursor = 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = min(100, max(10, total_steps // 10))
    t0, losses = time.time(), []

    for step in range(total_steps):
        cur_lr = FT.cosine_lr(step, total_steps, lr, warmup=warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if step < plant_steps:
            idx = order[step * n_pl: (step + 1) * n_pl]
            pl_seqs = [planted[k] for k in idx]
            n_bg = step_bs - len(pl_seqs)
        else:
            pl_seqs = []
            n_bg = step_bs
        if bg_cursor + n_bg > len(bg_perm):
            bg_perm = rng.permutation(len(bg_train))
            bg_cursor = 0
        bg_seqs = [[bos_id] + list(bg_train[int(k)]) for k in bg_perm[bg_cursor: bg_cursor + n_bg]]
        bg_cursor += n_bg

        all_seqs = pl_seqs + bg_seqs
        opt.zero_grad(set_to_none=True)
        if grad_accum == 1:
            batch = torch.tensor(all_seqs, dtype=torch.long, device=device)
            labels = batch.clone()
            labels[:, :1 + PREF_LEN] = -100  # supervise ONLY the 64 target tokens (after BOS + 128 prefix!)
            loss = model(input_ids=batch, labels=labels).loss
            loss.backward()
            val = float(loss.detach())
        else:
            micro = int(math.ceil(len(all_seqs) / grad_accum))
            val = 0.0
            for ms in range(0, len(all_seqs), micro):
                me = min(len(all_seqs), ms + micro)
                batch = torch.tensor(all_seqs[ms:me], dtype=torch.long, device=device)
                labels = batch.clone()
                labels[:, :1 + PREF_LEN] = -100
                loss = model(input_ids=batch, labels=labels).loss * ((me - ms) / len(all_seqs))
                loss.backward()
                val += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(val)
        if (step + 1) % 300 == 0 or step == total_steps - 1:
            print(f"    [{arm} lr={lr:.1e} s{seed}] step {step + 1:4d}/{total_steps} loss={np.mean(losses[-100:]):.4f} "
                  f"({(time.time() - t0) / 60:.1f}m)", flush=True)
    model.eval()
    return model, total_steps, (time.time() - t0) / 60


def score_text_clean(model, tokenizer, eval_df, ctx_by_ds, bg_leftout, bos_id, device, bs=64):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    sep_ids = tokenizer("\n\n", add_special_tokens=False).input_ids
    prefs = [[bos_id] + list(ids[:PREF_LEN]) for ids in eval_df.ids]
    tgts = [list(ids[PREF_LEN:]) for ids in eval_df.ids]
    alts = [list(a) for a in eval_df.alt_tgt]

    out = {}
    out["lp_orig"], out["minkpp"] = FT.score_conditional_nll(model, prefs, tgts, pad_id, device, bs)
    # 1. BOS-protected trim (drops tokens 1..k, KEEPS BOS at pos 0 -> pure RoPE shift invariance!)
    for k in TRIMS:
        p_keep = [[bos_id] + p[1 + k:] for p in prefs]
        out[f"lp_trim_keepbos_{k}"], _ = FT.score_conditional_nll(model, p_keep, tgts, pad_id, device, bs)
    # 2. Raw trim dropping BOS (transparently measures pos-0 attention sink effect!)
    for k in [1, 8]:
        p_drop = [p[1 + k:] for p in prefs]
        out[f"lp_trim_dropbos_{k}"], _ = FT.score_conditional_nll(model, p_drop, tgts, pad_id, device, bs)
    # 3. True BPE-dropout positive control (~50% target tokens split!)
    out["lp_bpe_dropout"], _ = FT.score_conditional_nll(model, prefs, alts, pad_id, device, bs)

    # 4. Faithful CoDeC (target alone with BOS vs disjoint same-dataset context, 3 draws)
    full_seqs = [[bos_id] + list(s) for s in eval_df.ids]
    alone_lp, _ = FT.score_conditional_nll(model, [[bos_id] + list(s[:10]) for s in eval_df.ids],
                                           [list(s[10:]) for s in eval_df.ids], pad_id, device, bs)
    ctx_mat = np.full((len(eval_df), 3), np.nan, dtype=np.float64)
    for dr in range(3):
        c_prefs, c_tgts = [], []
        for i, r in enumerate(eval_df.itertuples(index=False)):
            pool = ctx_by_ds[r.dataset]
            pk = int(np.random.default_rng([0, 7, i, dr]).integers(len(pool)))
            c_prefs.append([bos_id] + list(pool[pk]) + sep_ids + list(r.ids[:10]))
            c_tgts.append(list(r.ids[10:]))
        ctx_mat[:, dr], _ = FT.score_conditional_nll(model, c_prefs, c_tgts, pad_id, device, max(1, bs // 2))
    out["codec_delta"] = np.nanmean(ctx_mat, axis=1) - alone_lp

    bg_lp, _ = FT.score_conditional_nll(model, [[bos_id] + list(x[:PREF_LEN]) for x in bg_leftout],
                                        [list(x[PREF_LEN:]) for x in bg_leftout], pad_id, device, bs)
    return pd.DataFrame(out), float(np.mean(bg_lp))


def summarize_clean(eval_df, b_sc, p_sc, bg_base, bg_plant):
    M_df = eval_df[["dataset", "doc_id", "unit", "dose"]].reset_index(drop=True).copy()
    scores = {
        "trace_loss_ref": p_sc["lp_orig"] - b_sc["lp_orig"],
        "raw_loss": p_sc["lp_orig"],
        "minkpp_ref": p_sc["minkpp"] - b_sc["minkpp"],
        "minkpp_raw": p_sc["minkpp"],
        "codec_clean": -p_sc["codec_delta"],
        "bpe_dropout_drop": p_sc["lp_orig"] - p_sc["lp_bpe_dropout"],
        "bpe_dropout_drop_base": b_sc["lp_orig"] - b_sc["lp_bpe_dropout"],
    }
    for k in TRIMS:
        scores[f"trim_keepbos_{k}"] = p_sc["lp_orig"] - p_sc[f"lp_trim_keepbos_{k}"]
        scores[f"trim_keepbos_{k}_base"] = b_sc["lp_orig"] - b_sc[f"lp_trim_keepbos_{k}"]
    for k in [1, 8]:
        scores[f"trim_dropbos_{k}"] = p_sc["lp_orig"] - p_sc[f"lp_trim_dropbos_{k}"]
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


def _recover_chosen_lr(out: Path, config: dict):
    """Recover cached health-gated LR on resume so restarts never re-run the LR sweep."""
    if config.get("learning_rate") is not None:
        return float(config["learning_rate"])
    lr_p = out / "chosen_lr.json"
    if lr_p.exists():
        return float(json.loads(lr_p.read_text())["chosen_lr"])
    for sp in sorted(out.glob("*_s*/summary.csv")):
        try:
            df = pd.read_csv(sp)
            if "lr" in df.columns and len(df) > 0:
                return float(df["lr"].iloc[0])
        except Exception:
            pass
    return None


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    arms = config.get("arms", ["exact"])
    if (out / "report_agg.csv").exists() and all(
        (out / f"{arm}_s{seed}" / "summary.csv").exists()
        for seed in config["seeds"] for arm in arms
    ):
        print(f"[skip] {config['tag']} already complete in {out}", flush=True)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    with RunRecord(out, config) as record:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        tokenizer = AutoTokenizer.from_pretrained(config["model"])
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        raw_ds = FT.load_post_pile_datasets()
        bg_all = FT.load_wikitext_background(tokenizer, max_chunks=config.get("max_bg_chunks", 120000))
        bg_leftout = bg_all[:1000]
        bg_train = bg_all[1000:]

        chosen_lr = _recover_chosen_lr(out, config)
        if chosen_lr is not None and config.get("lr_grid") and config.get("learning_rate") is None:
            print(f"[resume] Recovered cached health-gated text LR: {chosen_lr:.1e}", flush=True)
            (out / "chosen_lr.json").write_text(json.dumps(dict(chosen_lr=chosen_lr), indent=2))
            record.note("chosen_lr", chosen_lr)

        if config.get("lr_grid") and chosen_lr is None:
            df0 = build_text_benchmark_with_margin(tokenizer, raw_ds, group_seed=0, n_per_ds=config.get("n_per_ds", 400))
            ctx0 = {ds: list(g.ids) for ds, g in df0[df0.dose == -1].groupby("dataset")}
            ev0 = df0[df0.dose >= 0].reset_index(drop=True)
            b0_cache = out / "base_s0.parquet"
            b0_bg_p = out / "base_s0_bg.json"
            if b0_cache.exists() and b0_bg_p.exists():
                b_sc0 = pq.read_table(b0_cache).to_pandas()
                bg_b0 = json.loads(b0_bg_p.read_text())["bg_lp"]
            else:
                base_m = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float32).to(device)
                b_sc0, bg_b0 = score_text_clean(base_m, tokenizer, ev0, ctx0, bg_leftout, bos_id, device, bs=config.get("score_batch", 64))
                pq.write_table(pa.Table.from_pandas(b_sc0, preserve_index=False), b0_cache)
                b0_bg_p.write_text(json.dumps(dict(bg_lp=bg_b0)))
                del base_m; torch.cuda.empty_cache()

            gate_log = []
            eff_bs = config.get("effective_batch_size", 64)
            for cand_lr in sorted(config["lr_grid"], reverse=True):
                m_c, _, tmin_c = train_text_arm(config["model"], ev0, bg_train, bos_id, "exact", cand_lr, 0, device,
                                                bs=config.get("batch_size", 64), eff_bs=eff_bs,
                                                cooldown=config.get("cooldown_steps", 50))
                p_sc0, bg_p0 = score_text_clean(m_c, tokenizer, ev0, ctx0, bg_leftout, bos_id, device, bs=config.get("score_batch", 64))
                M_df0, summ0, r_d0, r_bg = summarize_clean(ev0, b_sc0, p_sc0, bg_b0, bg_p0)
                gate_log.append(dict(lr=cand_lr, ppl_d0_ratio=r_d0, ppl_bg_ratio=r_bg))
                print(f"  [text health gate] lr={cand_lr:.1e} -> ppl_d0={r_d0:.4f}, ppl_bg={r_bg:.4f}", flush=True)
                del m_c; torch.cuda.empty_cache()
                if r_d0 <= 1.05 and r_bg <= 1.05:
                    chosen_lr = cand_lr
                    # Reuse passing exact_s0 result directly so seed 0 is never trained twice!
                    if "exact" in arms:
                        (out / "exact_s0").mkdir(parents=True, exist_ok=True)
                        summ0["arm"] = "exact"; summ0["seed"] = 0; summ0["lr"] = chosen_lr; summ0["model"] = config["tag"]
                        pq.write_table(pa.Table.from_pandas(M_df0, preserve_index=False), out / "exact_s0" / "scores.parquet")
                        summ0.to_csv(out / "exact_s0" / "summary.csv", index=False)
                        print(f"[{config['tag']} exact s0] (from gate) ppl_d0={r_d0:.4f}, ppl_bg={r_bg:.4f}, train={tmin_c:.1f}m", flush=True)
                    break
            if chosen_lr is None:
                print(f"  WARNING: no LR in {config['lr_grid']} met ppl_d0<=1.05; falling back to min LR!", flush=True)
                chosen_lr = min(config["lr_grid"])
            (out / "chosen_lr.json").write_text(json.dumps(dict(chosen_lr=chosen_lr, gate_log=gate_log), indent=2))
            record.note("health_gate_log", gate_log)
            record.note("chosen_lr", chosen_lr)
            print(f"Chosen health-gated text LR: {chosen_lr:.1e}", flush=True)

        all_sum = []
        for seed in config["seeds"]:
            df = build_text_benchmark_with_margin(tokenizer, raw_ds, group_seed=seed, n_per_ds=config.get("n_per_ds", 400))
            ctx = {ds: list(g.ids) for ds, g in df[df.dose == -1].groupby("dataset")}
            ev = df[df.dose >= 0].reset_index(drop=True)
            print(f"[text s{seed}] mean BPE-dropout target flip = {ev.bpe_chg.mean():.1f}%", flush=True)

            base_cache = out / f"base_s{seed}.parquet"
            base_bg_p = out / f"base_s{seed}_bg.json"
            if base_cache.exists() and base_bg_p.exists():
                b_sc = pq.read_table(base_cache).to_pandas()
                bg_b = json.loads(base_bg_p.read_text())["bg_lp"]
            else:
                base_m = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float32).to(device)
                b_sc, bg_b = score_text_clean(base_m, tokenizer, ev, ctx, bg_leftout, bos_id, device, bs=config.get("score_batch", 64))
                pq.write_table(pa.Table.from_pandas(b_sc, preserve_index=False), base_cache)
                base_bg_p.write_text(json.dumps(dict(bg_lp=bg_b)))
                del base_m; torch.cuda.empty_cache()

            for arm in arms:
                sum_path = out / f"{arm}_s{seed}" / "summary.csv"
                if sum_path.exists():
                    all_sum.append(pd.read_csv(sum_path))
                    continue
                (out / f"{arm}_s{seed}").mkdir(parents=True, exist_ok=True)
                pl_m, _, tmin = train_text_arm(config["model"], ev, bg_train, bos_id, arm, chosen_lr, seed, device,
                                               bs=config.get("batch_size", 64),
                                               eff_bs=config.get("effective_batch_size", 64),
                                               cooldown=config.get("cooldown_steps", 50))
                p_sc, bg_p = score_text_clean(pl_m, tokenizer, ev, ctx, bg_leftout, bos_id, device, bs=config.get("score_batch", 64))
                M_df, summ, r_d0, r_bg = summarize_clean(ev, b_sc, p_sc, bg_b, bg_p)
                summ["arm"] = arm; summ["seed"] = seed; summ["lr"] = chosen_lr; summ["model"] = config["tag"]
                pq.write_table(pa.Table.from_pandas(M_df, preserve_index=False), out / f"{arm}_s{seed}" / "scores.parquet")
                summ.to_csv(sum_path, index=False)
                all_sum.append(summ)
                print(f"[{config['tag']} {arm} s{seed}] ppl_d0={r_d0:.4f}, ppl_bg={r_bg:.4f}, train={tmin:.1f}m", flush=True)
                del pl_m; torch.cuda.empty_cache()

        full = pd.concat(all_sum, ignore_index=True)
        full.to_csv(out / "all_summaries.csv", index=False)
        agg = full.groupby(["model", "arm", "score", "dose"]).agg(
            auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
            tpr1_mean=("tpr1", "mean"), ppl_d0=("ppl_d0_ratio", "mean"),
            ppl_bg=("ppl_bg_ratio", "mean")).reset_index()
        agg.to_csv(out / "report_agg.csv", index=False)
        lines = [f"Clean BOS-Protected Text Control: {config['tag']} (lr={chosen_lr:.1e}, arms={arms}, seeds={config['seeds']})\n"]
        for arm, g in agg.groupby("arm"):
            lines.append(f"== arm: {arm} (ppl_d0={g.ppl_d0.iloc[0]:.4f}, ppl_bg={g.ppl_bg.iloc[0]:.4f})")
            piv = g.pivot(index="score", columns="dose", values="auc_mean")
            piv["d64_tpr1"] = g[g.dose == 64].set_index("score")["tpr1_mean"]
            lines.append(piv.round(3).to_string())
            lines.append("")
        (out / "report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
    print("done")


if __name__ == "__main__":
    main()
