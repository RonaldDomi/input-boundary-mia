"""Full multi-metric shift-knob sweep across Text (Pythia-160M), Binned TSFM (Chronos-T5),
and Patched TSFMs (Chronos-3 p=16, TimesFM-2.0 p=32).

For each representation and each shift knob value (scale offset, oldest-value trim, forecast-start shift,
or BPE mid-word re-tokenization), measures BOTH:
  1. Input change % (exact % of target bin/token IDs or context patches altered vs unshifted 0)
  2. Model prediction metrics separately for 64-copy members and 0-copy non-members
     (NLL/PPL/top-1 acc/MAE for token models; pinball/MAE/MSE/log-density for quantile models)
  3. Every MIA (AUC & TPR@1%FPR) evaluated AT THAT SHIFTED INPUT:
     - raw_loss, ref_loss (vs base at same shift), mink (20%), minkpp (20%), minkpp_ref,
       snaive_cal / neighbour_cal, codec, recall, con_recall (text), and shift_diff (shifted - exact).

Reuses already-saved exact_s0 checkpoints for Chronos-T5, Chronos-3, and TimesFM-2.0, and trains
one healthy seed-0 Pythia-160M checkpoint (lr=2e-6, ~2.8 min on 1 GPU) if not saved.

    uv run python src/run_shift_knob.py
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import c3_score as C3
import framing_pool as P
import measure_nohist as M
import run_framing_text as FT
import run_framing_tsfm as FTS
from codec_ts import own_scale
from nh2_analysis import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("SHIFT_KNOB_OUT", "outputs/shift_knob"))


def _metrics_dict(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64)
    n = np.asarray(n_vals, dtype=np.float64)
    m = m[np.isfinite(m)]
    n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def _emit_row(rows, model_label, knob, setting, inp_chg_pct, extra_stats, score_map, is_mem, base_score_map=None):
    base = dict(
        model=model_label,
        knob=knob,
        setting=str(setting),
        input_change_pct=float(inp_chg_pct),
        **extra_stats,
    )
    for sname, arr in score_map.items():
        r = _metrics_dict(arr[is_mem], arr[~is_mem])
        base[f"{sname}_auc"] = r["auc"]
        base[f"{sname}_tpr1"] = r["tpr1"]
        # Per-example break rate & sign-flip rate relative to unshifted (setting 0)
        if base_score_map is not None and sname in base_score_map:
            a0 = base_score_map[sname]
            m0, n0 = a0[is_mem], a0[~is_mem]
            m1, n1 = arr[is_mem], arr[~is_mem]
            ok_n = n0[np.isfinite(n0)]
            if len(ok_n) >= 5:
                thr0 = float(np.quantile(ok_n, 0.99))
                caught0 = np.isfinite(m0) & np.isfinite(m1) & (m0 > thr0)
                base[f"{sname}_break_tpr1"] = float((m1[caught0] <= thr0).mean()) if caught0.sum() >= 3 else np.nan
            # Sign-flip rate among initially positive members (> 0) and initially positive non-members (> 0)
            pos_m = np.isfinite(m0) & np.isfinite(m1) & (m0 > 0)
            pos_n = np.isfinite(n0) & np.isfinite(n1) & (n0 > 0)
            base[f"{sname}_signflip_mem"] = float((m1[pos_m] <= 0).mean()) if pos_m.sum() >= 5 else np.nan
            base[f"{sname}_signflip_non"] = float((n1[pos_n] <= 0).mean()) if pos_n.sum() >= 5 else np.nan
    rows.append(base)


def _balanced_sub(df, n_each=200):
    rng = np.random.default_rng(42)
    m = df[df.dose == 64]
    n = df[df.dose == 0]
    if len(m) > n_each:
        m = m.iloc[rng.choice(len(m), n_each, replace=False)]
    if len(n) > n_each:
        n = n.iloc[rng.choice(len(n), n_each, replace=False)]
    return pd.concat([m, n], ignore_index=True)


# ==============================================================================
# 1. CHRONOS-T5 (BINNED TSFM)
# ==============================================================================
@torch.no_grad()
def _t5_full_pass(model, tok, pairs, batch_size=128):
    """Return per-example arrays: nll, nll_jacobian, top1_acc, mink20, minkpp20, exp_mae_norm,
    plus within-series nll split on bin-flipped vs bin-unchanged positions (Tao & Shokri 2025 check)."""
    device = next(model.parameters()).device
    pad = model.config.pad_token_id
    centers = tok.centers.to(device)
    n_special = tok.config.n_special_tokens
    n_bins = len(centers)

    nll_l, nll_jac_l, acc_l, mk_l, mkpp_l, mae_l = [], [], [], [], [], []
    nll_flip_l, nll_same_l = [], []
    for s in range(0, len(pairs), batch_size):
        b = pairs[s: s + batch_size]
        max_in = max(len(x["ids"]) for x in b)
        max_lb = max(len(x["labels"]) for x in b)
        ids = torch.full((len(b), max_in), pad, dtype=torch.long, device=device)
        mask = torch.zeros((len(b), max_in), dtype=torch.long, device=device)
        lab = torch.full((len(b), max_lb), -100, dtype=torch.long, device=device)
        for r, x in enumerate(b):
            ids[r, :len(x["ids"])] = torch.as_tensor(x["ids"], dtype=torch.long)
            mask[r, :len(x["mask"])] = torch.as_tensor(x["mask"], dtype=torch.long)
            lab[r, :len(x["labels"])] = torch.as_tensor(x["labels"], dtype=torch.long)
        logits = model(input_ids=ids, attention_mask=mask, labels=lab).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        probs = logp.exp()
        mu = (probs * logp).sum(dim=-1)
        sd = ((probs * (logp - mu.unsqueeze(-1)) ** 2).sum(dim=-1)).sqrt().clamp(min=1e-6)
        preds = logits.argmax(dim=-1)
        bin_probs = probs[..., n_special: n_special + n_bins]
        bin_probs = bin_probs / bin_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        exp_val = (bin_probs * centers[None, None, :]).sum(dim=-1)

        for r, x in enumerate(b):
            sp = int(x.get("start_pos", 1))
            L_tgt = len(x["labels"]) - 1  # drop EOS
            if L_tgt <= sp:
                for lst in (nll_l, nll_jac_l, acc_l, mk_l, mkpp_l, mae_l, nll_flip_l, nll_same_l):
                    lst.append(np.nan)
                continue
            pos = torch.arange(sp, L_tgt, device=device)
            tgt = lab[r, pos]
            tlp = logp[r, pos, tgt]
            tz = (tlp - mu[r, pos]) / sd[r, pos]
            k20 = max(1, int(0.2 * len(tlp)))
            mean_nll = float(-tlp.mean().cpu())
            # Theis (2016) / LLMTime (2023) change-of-variables Jacobian correction: -log p_cont = -log p_bin + log(scale)
            jac = float(x.get("log_scale_ratio", 0.0))
            nll_l.append(mean_nll)
            nll_jac_l.append(mean_nll + jac)
            acc_l.append(float((preds[r, pos] == tgt).float().mean().cpu()))
            mk_l.append(float(torch.sort(tlp).values[:k20].mean().cpu()))
            mkpp_l.append(float(torch.sort(tz).values[:k20].mean().cpu()))
            bin_idx = (tgt - n_special).clamp(0, n_bins - 1)
            true_val = centers[bin_idx]
            mae_l.append(float((exp_val[r, pos] - true_val).abs().mean().cpu()))

            # Per-position diagnostic: bin-flipped vs bin-unchanged steps (Tao & Shokri 2025)
            fmask = x.get("flip_mask")
            if fmask is not None and len(fmask) == len(pos):
                fm = torch.as_tensor(fmask, dtype=torch.bool, device=device)
                nll_flip_l.append(float(-tlp[fm].mean().cpu()) if fm.any() else np.nan)
                nll_same_l.append(float(-tlp[~fm].mean().cpu()) if (~fm).any() else np.nan)
            else:
                nll_flip_l.append(np.nan)
                nll_same_l.append(np.nan)

    return dict(
        nll=np.asarray(nll_l, dtype=np.float64),
        nll_jac=np.asarray(nll_jac_l, dtype=np.float64),
        acc=np.asarray(acc_l, dtype=np.float64),
        mink=np.asarray(mk_l, dtype=np.float64),
        minkpp=np.asarray(mkpp_l, dtype=np.float64),
        mae=np.asarray(mae_l, dtype=np.float64),
        nll_flip=np.asarray(nll_flip_l, dtype=np.float64),
        nll_same=np.asarray(nll_same_l, dtype=np.float64),
    )


def run_t5_knob(df, series_of, ctx_by_ds, device):
    ckpt = Path("outputs/dilution_t5/exact_s0/checkpoint")
    if not (ckpt / "config.json").exists():
        print("Skipping T5: missing", ckpt, flush=True)
        return []
    print("\n=== SHIFT KNOB: Chronos-T5-small (binned) ===", flush=True)
    sub = _balanced_sub(df, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()
    snaive = sub.snaive.to_numpy(dtype=np.float64)

    pasts = [series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]
    futs = [series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]
    s_hists = [own_scale(p) for p in pasts]

    bk_base = FTS.load_backend("t5", "amazon/chronos-t5-small", device)
    bk_pl = FTS.load_backend("t5", str(ckpt), device)
    tok = bk_pl["tok"]
    m_base = bk_base["model"].eval()
    m_pl = bk_pl["model"].eval()

    # Exact baseline target bin IDs (for exact % changed measurement)
    orig_labs = [M.encode(tok, None, p, f, sh, 512)[2][1:-1] for p, f, sh in zip(pasts, futs, s_hists)]

    def build_pairs_and_chg(knob, val):
        pairs, chgs = [], []
        for idx, (p, f, sh, olab) in enumerate(zip(pasts, futs, s_hists, orig_labs)):
            r = sub.iloc[idx]
            y_full = series_of[r.dataset][r.series]
            if knob == "scale":
                sc = sh * (1.0 + val / 100.0)
                ids, mask, lab, *_ = M.encode(tok, None, p, f, sc, 512)
                tlab = lab[1:-1]
                sp = 1
            elif knob == "trim":
                pk = p[val:]
                sc = own_scale(pk)
                ids, mask, lab, *_ = M.encode(tok, None, pk, f, sc, 512)
                tlab = lab[1:-1]
                sp = 1
            elif knob == "shift":
                p_sh = y_full[r.start - P.L - val: r.start - val]
                f_sh = y_full[r.start - val: r.start + P.H]
                sc = own_scale(p_sh)
                ids, mask, lab, *_ = M.encode(tok, None, p_sh, f_sh, sc, 512)
                sp = int(val) + 1
                tlab = lab[sp: sp + len(olab)]
            else:
                raise ValueError(knob)
            fmask = (tlab != olab) if len(tlab) == len(olab) else None
            chgs.append(float(np.mean(fmask)) if fmask is not None else np.nan)
            log_sr = math.log(max(sc, 1e-8) / max(sh, 1e-8))
            pairs.append(dict(ids=ids, mask=mask, labels=lab, start_pos=sp,
                              log_scale_ratio=log_sr, flip_mask=fmask))
        return pairs, 100.0 * float(np.nanmean(chgs))

    # Clean same-dataset foreign context for CoDeC and ReCaLL (1 draw, 256-step prefix -> 10x faster!)
    def build_ctx_pairs(knob, val, dr=0):
        pairs = []
        for idx, (p, f, sh) in enumerate(zip(pasts, futs, s_hists)):
            r = sub.iloc[idx]
            pool = ctx_by_ds[r.dataset]
            pk = int(np.random.default_rng([11, dr, idx]).integers(len(pool)))
            c = pool[pk][-256:]
            sc = sh * (1.0 + val / 100.0) if knob == "scale" else (own_scale(p[val:]) if knob == "trim" else own_scale(series_of[r.dataset][r.series][r.start - P.L - val: r.start - val]))
            p_use = p if knob == "scale" else (p[val:] if knob == "trim" else series_of[r.dataset][r.series][r.start - P.L - val: r.start - val])
            f_use = f if knob != "shift" else series_of[r.dataset][r.series][r.start - val: r.start + P.H]
            sp = 1 if knob != "shift" else int(val) + 1
            ids, mask, lab, *_ = M.encode(tok, c, p_use, f_use, sc, 512, own_scale(c))
            pairs.append(dict(ids=ids, mask=mask, labels=lab, start_pos=sp))
        return pairs

    # Score exact (0) once for shift_diff & break-rate reference
    p0, _ = build_pairs_and_chg("scale", 0.0)
    pl0 = _t5_full_pass(m_pl, tok, p0)
    bs0 = _t5_full_pass(m_base, tok, p0)
    ctx0 = _t5_full_pass(m_pl, tok, build_ctx_pairs("scale", 0.0, 0))["nll"]
    base_map0 = dict(
        raw_loss=-pl0["nll"], ref_loss=bs0["nll"] - pl0["nll"],
        mink=pl0["mink"], minkpp=pl0["minkpp"], minkpp_ref=pl0["minkpp"] - bs0["minkpp"],
        snaive_cal=-pl0["nll"] + snaive, codec=ctx0 - pl0["nll"],
        recall=ctx0 / np.maximum(pl0["nll"], 1e-6),
    )

    knobs = [
        ("scale_pct", [0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]),
        ("trim_oldest", [0, 1, 2, 4, 8, 16, 32]),
        ("start_shift", [0, 1, 2, 4, 8, 12, 16, 24, 32]),
    ]
    rows, per_ex = [], []
    for kname, vals in knobs:
        internal_k = "scale" if kname == "scale_pct" else ("trim" if kname == "trim_oldest" else "shift")
        for v in vals:
            pairs, chg_pct = build_pairs_and_chg(internal_k, v)
            pl = pl0 if (v == 0 or v == 0.0) else _t5_full_pass(m_pl, tok, pairs)
            bs = bs0 if (v == 0 or v == 0.0) else _t5_full_pass(m_base, tok, pairs)
            ctx_nll = ctx0 if (v == 0 or v == 0.0) else _t5_full_pass(m_pl, tok, build_ctx_pairs(internal_k, v, 0))["nll"]
            codec = ctx_nll - pl["nll"]
            recall = ctx_nll / np.maximum(pl["nll"], 1e-6)

            score_map = dict(
                raw_loss=-pl["nll"],
                ref_loss=bs["nll"] - pl["nll"],
                mink=pl["mink"],
                minkpp=pl["minkpp"],
                minkpp_ref=pl["minkpp"] - bs["minkpp"],
                snaive_cal=-pl["nll"] + snaive,
                codec=codec,
                recall=recall,
                shift_diff=pl["nll"] - pl0["nll"],
                shift_diff_jac=pl["nll_jac"] - pl0["nll_jac"],
                shift_diff_base=bs["nll"] - bs0["nll"],
                shift_diff_jac_base=bs["nll_jac"] - bs0["nll_jac"],
                ref_loss_flipped=bs["nll_flip"] - pl["nll_flip"],
                ref_loss_unchanged=bs["nll_same"] - pl["nll_same"],
            )
            extra = dict(
                mem_loss=float(np.nanmean(pl["nll"][is_mem])),
                non_loss=float(np.nanmean(pl["nll"][~is_mem])),
                mem_acc=float(100.0 * np.nanmean(pl["acc"][is_mem])),
                non_acc=float(100.0 * np.nanmean(pl["acc"][~is_mem])),
                mem_mae=float(np.nanmean(pl["mae"][is_mem])),
                non_mae=float(np.nanmean(pl["mae"][~is_mem])),
            )
            _emit_row(rows, "chronos-t5-small", kname, v, chg_pct, extra, score_map, is_mem, base_map0)
            if v in (0, 0.0, 0.5, 2.0, 4, 8, 16):
                per_ex.append(pd.DataFrame(dict(
                    dataset=sub.dataset, series=sub.series, is_mem=is_mem, knob=kname, setting=str(v),
                    nll=pl["nll"], ref_loss=score_map["ref_loss"], minkpp=pl["minkpp"],
                    codec=codec, shift_diff=score_map["shift_diff"],
                )))
            print(f"  [T5 {kname}={v}] chg={chg_pct:5.1f}% | ref={rows[-1]['ref_loss_auc']:.3f} ({100*rows[-1]['ref_loss_tpr1']:.1f}% brk={100*rows[-1].get('ref_loss_break_tpr1', np.nan):.0f}%) "
                  f"| mkpp={rows[-1]['minkpp_auc']:.3f} | codec={rows[-1]['codec_auc']:.3f} (sf={100*rows[-1].get('codec_signflip_mem', np.nan):.0f}%) "
                  f"| shift_diff={rows[-1]['shift_diff_auc']:.3f} ({100*rows[-1]['shift_diff_tpr1']:.1f}%)", flush=True)

    if per_ex:
        pd.concat(per_ex, ignore_index=True).to_parquet(OUT_DIR / "per_series_t5.parquet", index=False)

    del bk_base, bk_pl, m_base, m_pl
    torch.cuda.empty_cache()
    return rows


# ==============================================================================
# 2. PATCHED TSFMs (CHRONOS-3 p=16 AND TIMESFM-2.0 p=32)
# ==============================================================================
def run_patched_knob(kind, model_label, base_id, ckpt_path, patch_size, df, series_of, ctx_by_ds, device):
    ckpt = Path(ckpt_path)
    if not (ckpt / "config.json").exists():
        print(f"Skipping {model_label}: missing {ckpt}", flush=True)
        return []
    print(f"\n=== SHIFT KNOB: {model_label} (patch={patch_size}) ===", flush=True)
    sub = _balanced_sub(df, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()
    snaive = sub.snaive.to_numpy(dtype=np.float64)

    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start]
                         for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H]
                        for r in sub.itertuples(index=False)]).astype(np.float64)
    loc_all, scale_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, scale_all)

    bk_base = FTS.load_backend(kind, base_id, device)
    bk_pl = FTS.load_backend(kind, str(ckpt), device)
    bk_base["model"].eval()
    bk_pl["model"].eval()
    lv = bk_pl["levels"]
    i13 = C3.subset(lv, C3.LV13)
    i9 = C3.subset(lv, C3.LV9)
    lv_eval, idx_eval = (lv[i13], i13) if i13 is not None else (lv[i9], i9)
    i_med = int(np.argmin(np.abs(lv - 0.5)))

    def eval_q_metrics(bk, inp_np, shift_d=0, scale_mult=1.0, bs=128):
        x = inp_np * scale_mult
        q = FTS._forecast_q(bk, x, P.H + shift_d, bs)[:, :, shift_d: shift_d + P.H]
        # Undo scale_mult on predictions so we score on the exact same normalized target scale
        q = q / scale_mult
        qn = C3.norm(q, loc_all, scale_all)
        pin = C3.pinball(yn_all, qn[:, idx_eval], lv_eval).mean(1)
        med = qn[:, i_med, :]
        mae = np.mean(np.abs(yn_all - med), axis=1)
        mse = np.mean((yn_all - med) ** 2, axis=1)
        logf, _, z = C3.density_stats(yn_all, np.sort(qn, axis=1), lv)
        k20 = max(1, int(0.2 * P.H))
        mink = np.sort(logf, 1)[:, :k20].mean(1)
        minkpp = np.sort(z, 1)[:, :k20].mean(1)
        return dict(pin=pin, mae=mae, mse=mse, logd=logf.mean(1), mink=mink, minkpp=minkpp)

    def eval_c3_ctx(bk, inp_np, shift_d=0, scale_mult=1.0, bs=64):
        if kind != "c3":
            return np.full(len(sub), np.nan)
        x = inp_np * scale_mult
        others = []
        for i, r in enumerate(sub.itertuples(index=False)):
            pool = ctx_by_ds[r.dataset]
            pk = int(np.random.default_rng([19, 0, i]).integers(len(pool)))
            c = pool[pk]
            if len(c) > x.shape[1]:
                c = c[-x.shape[1]:]
            elif len(c) < x.shape[1]:
                c = np.pad(c, (x.shape[1] - len(c), 0), mode="edge")
            others.append(c)
        o_sub = np.stack(others).astype(np.float32) * scale_mult
        both = np.empty((2 * len(sub), x.shape[1]), dtype=np.float32)
        both[0::2] = x; both[1::2] = o_sub
        q = FTS._forecast_q(bk, both, P.H + shift_d, bs * 2,
                            group_ids_fn=lambda n: torch.arange(n // 2).repeat_interleave(2))[0::2, :, shift_d: shift_d + P.H]
        q = q / scale_mult
        qn = C3.norm(q, loc_all, scale_all)
        return C3.pinball(yn_all, qn[:, idx_eval], lv_eval).mean(1)

    def patch_broken_pct(knob, val):
        n_patches = P.L // patch_size
        if knob == "scale_pct":
            return 0.0  # linear rescaling cancels in InstanceNorm
        if knob == "trim_oldest":
            # Right-aligned patches: dropping k oldest values breaks patches only if k % patch_size != 0
            # Wait: Chronos-3 pads on the LEFT so right edge stays aligned! Let's report exact fraction of original patches whose contents changed.
            return 100.0 * (1.0 - max(0, (P.L - val) // patch_size) / n_patches) if (val % patch_size == 0) else 100.0
        if knob == "start_shift":
            if val == 0:
                return 0.0
            if val % patch_size == 0:
                return 100.0 * (val // patch_size) / n_patches
            return 100.0
        return np.nan

    pl0 = eval_q_metrics(bk_pl, past_all, 0, 1.0)
    bs0 = eval_q_metrics(bk_base, past_all, 0, 1.0)
    ctx0 = eval_c3_ctx(bk_pl, past_all, 0, 1.0)
    base_map0 = dict(
        raw_loss=-pl0["pin"],
        ref_loss=-np.log(np.maximum(pl0["pin"], 1e-8) / np.maximum(bs0["pin"], 1e-8)),
        logd_ref=pl0["logd"] - bs0["logd"],
        mink=pl0["mink"], minkpp=pl0["minkpp"], minkpp_ref=pl0["minkpp"] - bs0["minkpp"],
        snaive_cal=-np.log(np.maximum(pl0["pin"], 1e-8) / np.maximum(snaive, 1e-6)),
        codec=ctx0 - pl0["pin"], recall=ctx0 / np.maximum(pl0["pin"], 1e-8),
    )

    shifts = [0, 1, 4, 8, 16, 24, 32, 48] if patch_size == 32 else [0, 1, 2, 4, 8, 12, 16, 24, 32]
    knobs = [
        ("start_shift", shifts),
        ("trim_oldest", [0, 1, 2, 4, 8, 16, 32]),
        ("scale_pct", [0.0, 0.5, 2.0, 5.0]),
    ]
    rows, per_ex = [], []
    for kname, vals in knobs:
        for v in vals:
            if kname == "start_shift":
                inp = past_all if v == 0 else past_all[:, :-v]
                d_sh, sm = int(v), 1.0
            elif kname == "trim_oldest":
                inp = past_all if v == 0 else past_all[:, int(v):]
                d_sh, sm = 0, 1.0
            else:
                inp = past_all
                d_sh, sm = 0, 1.0 + float(v) / 100.0

            pl = pl0 if (v == 0 or v == 0.0) else eval_q_metrics(bk_pl, inp, d_sh, sm)
            bs = bs0 if (v == 0 or v == 0.0) else eval_q_metrics(bk_base, inp, d_sh, sm)
            ctx_pin = ctx0 if (v == 0 or v == 0.0) else eval_c3_ctx(bk_pl, inp, d_sh, sm)
            codec = ctx_pin - pl["pin"]
            recall = ctx_pin / np.maximum(pl["pin"], 1e-8)

            score_map = dict(
                raw_loss=-pl["pin"],
                ref_loss=-np.log(np.maximum(pl["pin"], 1e-8) / np.maximum(bs["pin"], 1e-8)),
                logd_ref=pl["logd"] - bs["logd"],
                mink=pl["mink"],
                minkpp=pl["minkpp"],
                minkpp_ref=pl["minkpp"] - bs["minkpp"],
                snaive_cal=-np.log(np.maximum(pl["pin"], 1e-8) / np.maximum(snaive, 1e-6)),
                codec=codec,
                recall=recall,
                shift_diff=np.log(np.maximum(pl["pin"], 1e-8) / np.maximum(pl0["pin"], 1e-8)),
                shift_diff_base=np.log(np.maximum(bs["pin"], 1e-8) / np.maximum(bs0["pin"], 1e-8)),
            )
            extra = dict(
                mem_loss=float(np.nanmean(pl["pin"][is_mem])),
                non_loss=float(np.nanmean(pl["pin"][~is_mem])),
                mem_mae=float(np.nanmean(pl["mae"][is_mem])),
                non_mae=float(np.nanmean(pl["mae"][~is_mem])),
                mem_mse=float(np.nanmean(pl["mse"][is_mem])),
                non_mse=float(np.nanmean(pl["mse"][~is_mem])),
            )
            chg_pct = patch_broken_pct(kname, v)
            _emit_row(rows, model_label, kname, v, chg_pct, extra, score_map, is_mem, base_map0)
            if v in (0, 0.0, 1, 8, 16, 32):
                per_ex.append(pd.DataFrame(dict(
                    dataset=sub.dataset, series=sub.series, is_mem=is_mem, knob=kname, setting=str(v),
                    pin=pl["pin"], ref_loss=score_map["ref_loss"], codec=codec, shift_diff=score_map["shift_diff"],
                )))
            print(f"  [{model_label} {kname}={v}] chg={chg_pct:5.1f}% | ref={rows[-1]['ref_loss_auc']:.3f} ({100*rows[-1]['ref_loss_tpr1']:.1f}% brk={100*rows[-1].get('ref_loss_break_tpr1', np.nan):.0f}%) "
                  f"| raw={rows[-1]['raw_loss_auc']:.3f} | shift_diff={rows[-1]['shift_diff_auc']:.3f} ({100*rows[-1]['shift_diff_tpr1']:.1f}%)", flush=True)

    if per_ex:
        pd.concat(per_ex, ignore_index=True).to_parquet(OUT_DIR / f"per_series_{kind}.parquet", index=False)

    del bk_base, bk_pl
    torch.cuda.empty_cache()
    return rows


# ==============================================================================
# 3. TEXT ANCHOR (PYTHIA-160M, BPE TOKENS)
# ==============================================================================
@torch.no_grad()
def _text_full_pass(model, prefs, tgts, pad_id, device, bs=64):
    """Return per-example arrays: nll, top1_acc, mink20, minkpp20."""
    nll_l, acc_l, mk_l, mkpp_l = [], [], [], []
    for s in range(0, len(tgts), bs):
        p_b = prefs[s: s + bs]
        t_b = tgts[s: s + bs]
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
        preds = logits.argmax(dim=-1)
        for r, (p, t) in enumerate(zip(p_b, t_b)):
            if len(p) > 0:
                pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=device)
            else:
                pos = torch.arange(0, len(t) - 1, device=device)
            tgt_toks = ids[r, pos + 1]
            tlp = logp[r, pos, tgt_toks]
            tz = (tlp - mu[r, pos]) / sd[r, pos]
            k20 = max(1, int(0.2 * len(tlp)))
            nll_l.append(float(-tlp.mean().cpu()))
            acc_l.append(float((preds[r, pos] == tgt_toks).float().mean().cpu()))
            mk_l.append(float(torch.sort(tlp).values[:k20].mean().cpu()))
            mkpp_l.append(float(torch.sort(tz).values[:k20].mean().cpu()))
    return dict(
        nll=np.asarray(nll_l, dtype=np.float64),
        acc=np.asarray(acc_l, dtype=np.float64),
        mink=np.asarray(mk_l, dtype=np.float64),
        minkpp=np.asarray(mkpp_l, dtype=np.float64),
    )


def run_text_knob(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("\n=== SHIFT KNOB: Pythia-160M (text BPE) ===", flush=True)
    model_name = "EleutherAI/pythia-160m"
    tok = AutoTokenizer.from_pretrained(model_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids

    raw_ds = FT.load_post_pile_datasets()
    bg_all = FT.load_wikitext_background(tok, max_chunks=120000)
    bg_train = bg_all[1000:]
    df = FT.build_text_benchmark(tok, raw_ds, group_seed=0, n_per_ds=500)
    ctx_by_ds = {ds: list(g.ids) for ds, g in df[df.dose == -1].groupby("dataset")}
    all_ds_names = sorted(ctx_by_ds.keys())
    ev = df[df.dose >= 0].reset_index(drop=True)

    # Train healthy seed-0 model at lr=2e-6 (takes ~2.8 min) or load cached checkpoint
    ckpt = OUT_DIR / "pythia160m_s0_ckpt"
    if (ckpt / "config.json").exists():
        m_pl = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32).to(device).eval()
    else:
        m_pl, _, _ = FT.train_text(model_name, ev, bg_train, lr=2e-6, seed=0, device=device, bs=64, cooldown=50)
        ckpt.mkdir(parents=True, exist_ok=True)
        m_pl.save_pretrained(ckpt)
    m_base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device).eval()

    sub = _balanced_sub(ev, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()
    prefs = [ids[:FT.PREF_LEN] for ids in sub.ids]
    tgts = [ids[FT.PREF_LEN:] for ids in sub.ids]
    alts = list(sub.alt_tgt)

    # Measure exact % of target token IDs changed under char_retok
    retok_chg = []
    for t0, t1 in zip(tgts, alts):
        n = min(len(t0), len(t1))
        same = sum(a == b for a, b in zip(t0[:n], t1[:n]))
        retok_chg.append(1.0 - same / max(len(t0), 1))
    retok_chg_pct = 100.0 * float(np.mean(retok_chg))

    pl0 = _text_full_pass(m_pl, prefs, tgts, pad_id, device)
    bs0 = _text_full_pass(m_base, prefs, tgts, pad_id, device)

    def ctx_nlls_for(p_list, t_list, same_domain=True):
        cp = []
        for i, (p, r) in enumerate(zip(p_list, sub.itertuples(index=False))):
            ds_pick = r.dataset if same_domain else all_ds_names[(all_ds_names.index(r.dataset) + 1) % len(all_ds_names)]
            pool = ctx_by_ds[ds_pick]
            pk = int(np.random.default_rng([31, int(same_domain), 0, i]).integers(len(pool)))
            cp.append(pool[pk][:128] + sep_ids + p)
        return _text_full_pass(m_pl, cp, t_list, pad_id, device, bs=64)["nll"]

    same0 = ctx_nlls_for(prefs, tgts, same_domain=True)
    diff0 = ctx_nlls_for(prefs, tgts, same_domain=False)
    base_map0 = dict(
        raw_loss=-pl0["nll"], ref_loss=bs0["nll"] - pl0["nll"],
        mink=pl0["mink"], minkpp=pl0["minkpp"], minkpp_ref=pl0["minkpp"] - bs0["minkpp"],
        codec=same0 - pl0["nll"], recall=diff0 / np.maximum(pl0["nll"], 1e-6),
        con_recall=diff0 - same0,
    )

    knobs = [
        ("trim_tokens", [0, 1, 2, 4, 8, 12, 16, 24, 32]),
        ("char_retok", [0, 1]),
    ]
    rows, per_ex = [], []
    for kname, vals in knobs:
        for v in vals:
            if kname == "trim_tokens":
                p_cur = [p[v:] for p in prefs]
                t_cur = tgts
                chg_pct = 0.0
            else:
                p_cur = prefs
                t_cur = tgts if v == 0 else alts
                chg_pct = 0.0 if v == 0 else retok_chg_pct

            pl = pl0 if v == 0 else _text_full_pass(m_pl, p_cur, t_cur, pad_id, device)
            bs = bs0 if v == 0 else _text_full_pass(m_base, p_cur, t_cur, pad_id, device)
            same_ctx = same0 if v == 0 else ctx_nlls_for(p_cur, t_cur, same_domain=True)
            diff_ctx = diff0 if v == 0 else ctx_nlls_for(p_cur, t_cur, same_domain=False)

            score_map = dict(
                raw_loss=-pl["nll"],
                ref_loss=bs["nll"] - pl["nll"],
                mink=pl["mink"],
                minkpp=pl["minkpp"],
                minkpp_ref=pl["minkpp"] - bs["minkpp"],
                codec=same_ctx - pl["nll"],
                recall=diff_ctx / np.maximum(pl["nll"], 1e-6),
                con_recall=diff_ctx - same_ctx,
                shift_diff=pl["nll"] - pl0["nll"],
                shift_diff_base=bs["nll"] - bs0["nll"],
            )
            extra = dict(
                mem_loss=float(np.nanmean(pl["nll"][is_mem])),
                non_loss=float(np.nanmean(pl["nll"][~is_mem])),
                mem_ppl=float(math.exp(np.nanmean(pl["nll"][is_mem]))),
                non_ppl=float(math.exp(np.nanmean(pl["nll"][~is_mem]))),
                mem_acc=float(100.0 * np.nanmean(pl["acc"][is_mem])),
                non_acc=float(100.0 * np.nanmean(pl["acc"][~is_mem])),
            )
            _emit_row(rows, "pythia-160m", kname, v, chg_pct, extra, score_map, is_mem, base_map0)
            if v in (0, 1, 4, 16):
                per_ex.append(pd.DataFrame(dict(
                    dataset=sub.dataset, doc_id=sub.doc_id, is_mem=is_mem, knob=kname, setting=str(v),
                    nll=pl["nll"], ref_loss=score_map["ref_loss"], minkpp=pl["minkpp"],
                    codec=score_map["codec"], shift_diff=score_map["shift_diff"],
                )))
            print(f"  [Pythia {kname}={v}] chg={chg_pct:5.1f}% | ref={rows[-1]['ref_loss_auc']:.3f} ({100*rows[-1]['ref_loss_tpr1']:.1f}% brk={100*rows[-1].get('ref_loss_break_tpr1', np.nan):.0f}%) "
                  f"| mkpp={rows[-1]['minkpp_auc']:.3f} ({100*rows[-1]['minkpp_tpr1']:.1f}% brk={100*rows[-1].get('minkpp_break_tpr1', np.nan):.0f}%) "
                  f"| shift_diff={rows[-1]['shift_diff_auc']:.3f} ({100*rows[-1]['shift_diff_tpr1']:.1f}%)", flush=True)

    if per_ex:
        pd.concat(per_ex, ignore_index=True).to_parquet(OUT_DIR / "per_series_text.parquet", index=False)

    del m_pl, m_base
    torch.cuda.empty_cache()
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_shift_knob.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        df, series_of = P.build_benchmark(group_seed=0)
        ctx_by_ds = {
            ds: [series_of[ds][int(r.series)][int(r.start) - P.L: int(r.start)] for r in g.itertuples(index=False)]
            for ds, g in df[df.dose == -1].groupby("dataset")
        }
        all_rows = []
        def _flush():
            if all_rows:
                pd.DataFrame(all_rows).to_csv(OUT_DIR / "shift_knob_results.csv", index=False)

        all_rows.extend(run_t5_knob(df, series_of, ctx_by_ds, device)); _flush()
        all_rows.extend(run_patched_knob(
            "c3", "chronos-3-small", "amazon/chronos-3-small",
            "outputs/dilution_c3/exact_s0/checkpoint", 16, df, series_of, ctx_by_ds, device)); _flush()
        all_rows.extend(run_patched_knob(
            "timesfm", "timesfm-2.0", "google/timesfm-2.0-500m-pytorch",
            "outputs/ladder_timesfm/exact_s0/checkpoint", 32, df, series_of, ctx_by_ds, device)); _flush()
        all_rows.extend(run_text_knob(device)); _flush()

        res = pd.DataFrame(all_rows)
        res.to_csv(OUT_DIR / "shift_knob_results.csv", index=False)

        # Write crisp readable summary report
        lines = ["Shift-Knob Full Multi-Metric Sweep (64-copy members vs 0-copy non-members, 200 each)\n"]
        cols = ["setting", "input_change_pct", "mem_loss", "non_loss",
                "ref_loss_auc", "ref_loss_tpr1", "ref_loss_break_tpr1",
                "raw_loss_auc", "minkpp_auc", "minkpp_tpr1",
                "codec_auc", "codec_signflip_mem", "shift_diff_auc", "shift_diff_tpr1"]
        for (ml, kn), g in res.groupby(["model", "knob"], sort=False):
            lines.append(f"\n== {ml} · knob: {kn} ==")
            keep = [c for c in cols if c in g.columns and g[c].notna().any()]
            lines.append(g[keep].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        report = "\n".join(lines) + "\n"
        (OUT_DIR / "report.txt").write_text(report)
        print("\n" + report, flush=True)
        record.note("n_rows", len(res))


if __name__ == "__main__":
    main()
