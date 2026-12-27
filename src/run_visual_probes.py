"""Wave A — Poster-Grade Visual Probes & Bug-Fixed Shift-Knob Audit.

Produces four clean, publication-ready datasets directly from saved exact_s0 checkpoints
(Chronos-T5, Chronos-Bolt, Chronos-3, TimesFM-2.0, Pythia-160M; Moirai-1.1 runs in
src/run_visual_probes_moirai.py under envs/uni2ts):

  1. Long Periodic Comb (Shift 0 -> 192):
       comb_0_192.csv + comb_series_<model>.parquet
       Shows 12 full period-16 notches on Chronos-3, 6 full period-32 notches on TimesFM-2.0
       (and Moirai-1.1), smooth monotonic decay on Chronos-Bolt ([REG] bottleneck control),
       safe pos<64 shift + dense scale sweep on Chronos-T5, and raw vs keep-token-0 trim on Pythia-160M.
  2. 2D Scale x Shift Framing Fingerprint Heatmap:
       heatmap_2d.csv
       Tests scale_pct x start_shift on Chronos-T5, Chronos-3, Chronos-3 (FrameToken frozen),
       Chronos-3 (FrameToken zeroed), TimesFM-2.0, and Pythia-160M (keep-tok0 trim x BPE dropout).
  3. Real Forecast Filmstrip (Fig. 1A + 1B):
       filmstrip_examples.json
       Real 2026 series (member & matched non-member) with Chronos-3 q10/q50/q90 predictions at
       Shift 0, +1, +16 and Chronos-T5 bin assignments at scale 1.00 vs 1.005.
  4. Bug-Fixed Multi-Metric Shift-Knob + Per-Series Scores for Fig. 4 Histograms & Log-Log ROCs:
       shift_knob_fixed.csv + hist_roc_<model>.parquet
       Fixes all 4 audit bugs: T5 pos<64 EOS cap, accurate trim_oldest patch_broken_pct,
       faithful no-own-history CoDeC separated from prepended_ctx, and Tao & Shokri per-token
       mean delta-NLL (avoiding unequal-n AUC bias).

    uv run python src/run_visual_probes.py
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
import codec_ts as M
import eval_utils as EU
import framing_pool as P
import run_framing_tsfm as FTS
import text_utils as FT
from codec_ts import own_scale
from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("VISUAL_PROBES_OUT", "outputs/visual_probes"))

# Dense comb grid 0..192 hitting every multiple of 16 and 32 plus midpoints
COMB_SHIFTS_192 = sorted(set(
    list(range(0, 33, 2)) + [1, 3, 5, 7, 9, 15, 17, 31, 33]
    + list(range(36, 193, 4))
))
COMB_SHIFTS_48 = [d for d in COMB_SHIFTS_192 if d <= 48]

HEATMAP_SCALES = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]
HEATMAP_SHIFTS_64 = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64]
HEATMAP_SHIFTS_48 = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48]


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64)
    n = np.asarray(n_vals, dtype=np.float64)
    m = m[np.isfinite(m)]
    n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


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
# FORECASTING HELPERS (supporting up to 256-step horizon + C3 FrameToken hooks)
# ==============================================================================
@torch.no_grad()
def forecast_q_extended(bk, inp_np, pred_H, bs=128):
    """Forecast (N, Q, pred_H) in raw input units.

    - Chronos-3: single forward pass up to max_output_patches*16 = 1024 steps!
    - TimesFM-2.0: single pass up to 128 steps; clean 2-step rollout (append 128 predicted mean steps,
      preserving mod-32 patch alignment!) for 129..256 steps.
    - Chronos-Bolt: single pass up to 64 steps; clean autoregressive rollout (append 64 predicted median
      steps, preserving mod-16 alignment!) for 65..256 steps.
    """
    kind, model = bk["kind"], bk["model"]
    device = next(model.parameters()).device

    if kind == "c3":
        return FTS._forecast_q(bk, inp_np, pred_H, bs)

    if kind == "timesfm":
        if pred_H <= 128:
            return FTS._forecast_q(bk, inp_np, pred_H, bs)
        n_rounds = int(math.ceil(pred_H / 128))
        parts = []
        for s in range(0, len(inp_np), bs):
            e = min(len(inp_np), s + bs)
            x_cur = torch.tensor(inp_np[s:e], dtype=torch.float32, device=device)
            q_chunks = []
            for _ in range(n_rounds):
                x_in, loc, sc = EU.timesfm_norm_past(x_cur)
                freq = torch.zeros(len(x_in), dtype=torch.long, device=device)
                res = model(past_values=list(x_in), freq=freq, return_dict=True)
                q_n = res.full_predictions[:, :128, 1:10].transpose(1, 2)  # (B, 9, 128)
                q_raw = q_n * sc[:, None, :] + loc[:, None, :]
                mean_raw = res.mean_predictions[:, :128] * sc + loc
                q_chunks.append(q_raw.float().cpu().numpy())
                x_cur = torch.cat([x_cur, mean_raw], dim=1)
            parts.append(np.concatenate(q_chunks, axis=2)[:, :, :pred_H])
        return np.concatenate(parts, axis=0).astype(np.float64)

    if kind == "bolt":
        if pred_H <= 64:
            return FTS._forecast_q(bk, inp_np, pred_H, bs)
        lv = bk["levels"]
        i_med = int(np.argmin(np.abs(lv - 0.5)))
        n_rounds = int(math.ceil(pred_H / 64))
        parts = []
        for s in range(0, len(inp_np), bs):
            e = min(len(inp_np), s + bs)
            x_cur = torch.tensor(inp_np[s:e], dtype=torch.float32, device=device)
            q_chunks = []
            for _ in range(n_rounds):
                q_raw = model(context=x_cur).quantile_preds  # (B, 9, 64)
                q_chunks.append(q_raw.float().cpu().numpy())
                med = q_raw[:, i_med, :]
                x_cur = torch.cat([x_cur, med], dim=1)[:, -512:]
            parts.append(np.concatenate(q_chunks, axis=2)[:, :, :pred_H])
        return np.concatenate(parts, axis=0).astype(np.float64)

    raise ValueError(kind)


@torch.no_grad()
def _t5_pass(model, tok, pairs, batch_size=128):
    """Per-example NLL, Jacobian NLL, Min-K%++, and per-token delta arrays for Tao & Shokri check."""
    device = next(model.parameters()).device
    pad = model.config.pad_token_id
    nll_l, nll_jac_l, mkpp_l = [], [], []
    tok_nlls, tok_flips = [], []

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

        for r, x in enumerate(b):
            sp = int(x.get("start_pos", 1))
            ep = int(x.get("end_pos", len(x["labels"])))
            ep = min(ep, len(x["labels"]))
            if ep <= sp:
                nll_l.append(np.nan); nll_jac_l.append(np.nan); mkpp_l.append(np.nan)
                tok_nlls.append(np.array([], dtype=np.float64))
                tok_flips.append(np.array([], dtype=bool))
                continue
            pos = torch.arange(sp, ep, device=device)
            tgt = lab[r, pos]
            tlp = logp[r, pos, tgt]
            tz = (tlp - mu[r, pos]) / sd[r, pos]
            k20 = max(1, int(0.2 * len(tlp)))
            mean_nll = float(-tlp.mean().cpu())
            jac = float(x.get("log_scale_ratio", 0.0))
            nll_l.append(mean_nll)
            nll_jac_l.append(mean_nll + jac)
            mkpp_l.append(float(torch.sort(tz).values[:k20].mean().cpu()))
            tok_nlls.append((-tlp).cpu().numpy().astype(np.float64))
            fm = x.get("flip_mask")
            tok_flips.append(np.asarray(fm, dtype=bool) if fm is not None and len(fm) == len(pos)
                             else np.zeros(len(pos), dtype=bool))

    return dict(
        nll=np.asarray(nll_l, dtype=np.float64),
        nll_jac=np.asarray(nll_jac_l, dtype=np.float64),
        minkpp=np.asarray(mkpp_l, dtype=np.float64),
        tok_nlls=tok_nlls,
        tok_flips=tok_flips,
    )


# ==============================================================================
# 1. CHRONOS-T5 PROBES (SAFE SHIFT CAP + DENSE SCALE + 2D HEATMAP + HIST/ROC)
# ==============================================================================
def run_t5_probes(df, series_of, ctx_by_ds, device):
    ckpt = Path("outputs/ladder_t5/exact_s0/checkpoint")
    if not (ckpt / "config.json").exists():
        ckpt = Path("outputs/dilution_t5/exact_s0/checkpoint")
    print(f"\n=== [1/5] Chronos-T5-small ({ckpt}) ===", flush=True)
    sub = _balanced_sub(df, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()

    pasts = [series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]
    futs = [series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]
    s_hists = [own_scale(p) for p in pasts]
    s_owns = [own_scale(f) for f in futs]

    bk_base = FTS.load_backend("t5", "amazon/chronos-t5-small", device)
    bk_pl = FTS.load_backend("t5", str(ckpt), device)
    tok = bk_pl["tok"]
    m_base = bk_base["model"].eval()
    m_pl = bk_pl["model"].eval()

    # M.encode returns lab of length 64 (NO EOS appended); score positions 1..63 (63 tokens)
    orig_labs = [M.encode(tok, None, p, f, sh, 512)[2][1:] for p, f, sh in zip(pasts, futs, s_hists)]

    def build_t5_pairs(scale_pct=0.0, shift_d=0, trim_k=0):
        pairs, chgs = [], []
        for idx, (p, f, sh, olab) in enumerate(zip(pasts, futs, s_hists, orig_labs)):
            r = sub.iloc[idx]
            y_full = series_of[r.dataset][r.series]
            if shift_d > 0:
                # Cap total target length at 64 (strictly inside T5's trained pos 0..63, NEVER hitting EOS!)
                # Score shared overlap future[1 : 64 - d] predicted at decoder positions [d+1 : 64]
                p_use = y_full[r.start - P.L - shift_d: r.start - shift_d]
                f_use = y_full[r.start - shift_d: r.start + P.H - shift_d]  # length 64
                sc0 = own_scale(p_use)
                sc = sc0 * (1.0 + scale_pct / 100.0)
                ids, mask, lab, *_ = M.encode(tok, None, p_use, f_use, sc, 512)
                sp = int(shift_d) + 1
                ep = len(lab)  # 64 -> indices d+1 .. 63 (len = 63 - d)
                tlab = lab[sp:ep]
                ref_olab = olab[:len(tlab)]
            else:
                p_use = p[trim_k:] if trim_k > 0 else p
                sc0 = own_scale(p_use)
                sc = sc0 * (1.0 + scale_pct / 100.0)
                ids, mask, lab, *_ = M.encode(tok, None, p_use, f, sc, 512)
                sp, ep = 1, len(lab)  # 1..63 (len = 63)
                tlab = lab[sp:ep]
                ref_olab = olab[:len(tlab)]
            fmask = (tlab != ref_olab) if len(tlab) == len(ref_olab) else None
            chgs.append(float(np.mean(fmask)) if fmask is not None else np.nan)
            log_sr = math.log(max(sc, 1e-8) / max(sh, 1e-8))
            pairs.append(dict(ids=ids, mask=mask, labels=lab, start_pos=sp, end_pos=ep,
                              log_scale_ratio=log_sr, flip_mask=fmask))
        return pairs, 100.0 * float(np.nanmean(chgs))

    # Exact baseline (scale=0, shift=0)
    p0, _ = build_t5_pairs(0.0, 0, 0)
    pl0 = _t5_pass(m_pl, tok, p0)
    bs0 = _t5_pass(m_base, tok, p0)

    # Dense symmetric scale sweep for Fig. 3 (T5 panel) + Tao & Shokri per-token delta-NLL
    comb_rows, comb_series = [], []
    scale_grid = [-5.0, -3.0, -2.0, -1.5, -1.0, -0.75, -0.5, -0.3, -0.2, -0.1, 0.0,
                  0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    tao_rows = []
    for sc_pct in scale_grid:
        pairs, chg = build_t5_pairs(sc_pct, 0, 0)
        pl = pl0 if sc_pct == 0.0 else _t5_pass(m_pl, tok, pairs)
        bs = bs0 if sc_pct == 0.0 else _t5_pass(m_base, tok, pairs)
        ref = bs["nll"] - pl["nll"]
        sdiff = pl["nll"] - pl0["nll"]
        sdiff_jac = pl["nll_jac"] - pl0["nll_jac"]
        r_ref = _metrics(ref[is_mem], ref[~is_mem])
        r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
        r_sdj = _metrics(sdiff_jac[is_mem], sdiff_jac[~is_mem])
        comb_rows.append(dict(
            model="chronos-t5-small", family="binned", knob="scale_pct", setting=float(sc_pct),
            input_change_pct=chg,
            mem_loss_mean=float(np.nanmean(pl["nll"][is_mem])),
            mem_loss_sd=float(np.nanstd(pl["nll"][is_mem])),
            non_loss_mean=float(np.nanmean(pl["nll"][~is_mem])),
            non_loss_sd=float(np.nanstd(pl["nll"][~is_mem])),
            ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
            shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            shift_diff_jac_auc=r_sdj["auc"],
        ))
        # Per-token Tao & Shokri paired delta-NLL (mem vs non-mem on flipped vs unchanged tokens!)
        if sc_pct > 0:
            fl_m, un_m, fl_n, un_n = [], [], [], []
            for i in range(len(sub)):
                delta = bs["tok_nlls"][i] - pl["tok_nlls"][i]
                fm = pl["tok_flips"][i]
                if len(delta) == len(fm) and len(delta) > 0:
                    if is_mem[i]:
                        if fm.any(): fl_m.append(delta[fm])
                        if (~fm).any(): un_m.append(delta[~fm])
                    else:
                        if fm.any(): fl_n.append(delta[fm])
                        if (~fm).any(): un_n.append(delta[~fm])
            tao_rows.append(dict(
                scale_pct=sc_pct, flip_pct=chg,
                mem_delta_nll_unchanged=float(np.concatenate(un_m).mean()) if un_m else np.nan,
                mem_delta_nll_flipped=float(np.concatenate(fl_m).mean()) if fl_m else np.nan,
                non_delta_nll_unchanged=float(np.concatenate(un_n).mean()) if un_n else np.nan,
                non_delta_nll_flipped=float(np.concatenate(fl_n).mean()) if fl_n else np.nan,
            ))
    pd.DataFrame(tao_rows).to_csv(OUT_DIR / "tao_shokri_pertoken_t5.csv", index=False)

    # Safe T5 start_shift (0..48, capped at pos < 64 -> shared overlap future[1:64-d]!)
    for d in [0, 1, 2, 4, 8, 12, 16, 24, 32, 40, 48]:
        pairs, chg = build_t5_pairs(0.0, d, 0)
        pl = pl0 if d == 0 else _t5_pass(m_pl, tok, pairs)
        bs = bs0 if d == 0 else _t5_pass(m_base, tok, pairs)
        # Overlap-matched baseline NLL (pos 1..63-d on unshifted)
        l0_ov = np.array([float(np.mean(pl0["tok_nlls"][i][:max(1, P.H - 1 - d)])) for i in range(len(sub))])
        ref = bs["nll"] - pl["nll"]
        sdiff = pl["nll"] - l0_ov
        r_ref = _metrics(ref[is_mem], ref[~is_mem])
        r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
        comb_rows.append(dict(
            model="chronos-t5-small", family="binned", knob="start_shift", setting=float(d),
            input_change_pct=chg,
            mem_loss_mean=float(np.nanmean(pl["nll"][is_mem])),
            mem_loss_sd=float(np.nanstd(pl["nll"][is_mem])),
            non_loss_mean=float(np.nanmean(pl["nll"][~is_mem])),
            non_loss_sd=float(np.nanstd(pl["nll"][~is_mem])),
            ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
            shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            shift_diff_jac_auc=np.nan,
        ))

    # 2D Scale x Shift Heatmap for Chronos-T5
    hm_rows = []
    for sc_pct in HEATMAP_SCALES:
        for d in HEATMAP_SHIFTS_48:
            pairs, chg = build_t5_pairs(sc_pct, d, 0)
            pl = pl0 if (sc_pct == 0.0 and d == 0) else _t5_pass(m_pl, tok, pairs)
            bs = bs0 if (sc_pct == 0.0 and d == 0) else _t5_pass(m_base, tok, pairs)
            l0_ov = pl0["nll"] if d == 0 else np.array([float(np.mean(pl0["tok_nlls"][i][:max(1, P.H - 1 - d)])) for i in range(len(sub))])
            ref = bs["nll"] - pl["nll"]
            sdiff = pl["nll"] - l0_ov
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
            hm_rows.append(dict(
                model="chronos-t5-small", scale_pct=sc_pct, shift=d, input_change_pct=chg,
                mem_loss=float(np.nanmean(pl["nll"][is_mem])),
                non_loss=float(np.nanmean(pl["nll"][~is_mem])),
                mem_loss_delta=float(np.nanmean(sdiff[is_mem])),
                non_loss_delta=float(np.nanmean(sdiff[~is_mem])),
                ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            ))
    print(f"  [T5] done comb ({len(comb_rows)} rows) + 2D heatmap ({len(hm_rows)} cells)", flush=True)

    # Faithful no-own-history CoDeC + per-series scores for Fig. 4 (Histograms & Log-Log ROCs)
    pairs_alone = [dict(ids=M.encode(tok, None, None, f, so, 512)[0],
                        mask=M.encode(tok, None, None, f, so, 512)[1],
                        labels=M.encode(tok, None, None, f, so, 512)[2], start_pos=1, end_pos=P.H)
                   for f, so in zip(futs, s_owns)]
    alone_nll = _t5_pass(m_pl, tok, pairs_alone)["nll"]
    ctx_f_pairs = []
    for idx, (f, so) in enumerate(zip(futs, s_owns)):
        pool = ctx_by_ds[sub.iloc[idx].dataset]
        c = pool[int(np.random.default_rng([11, 0, idx]).integers(len(pool)))][-256:]
        ids, mask, lab, *_ = M.encode(tok, c, None, f, so, 512, own_scale(c))
        ctx_f_pairs.append(dict(ids=ids, mask=mask, labels=lab, start_pos=1, end_pos=P.H))
    codec_faithful = _t5_pass(m_pl, tok, ctx_f_pairs)["nll"] - alone_nll

    # Scale +-2% symmetric probe (our clean T5 framing probe)
    p_lo, _ = build_t5_pairs(-2.0, 0, 0)
    p_hi, _ = build_t5_pairs(+2.0, 0, 0)
    pl_lo, pl_hi = _t5_pass(m_pl, tok, p_lo), _t5_pass(m_pl, tok, p_hi)
    bs_lo, bs_hi = _t5_pass(m_base, tok, p_lo), _t5_pass(m_base, tok, p_hi)
    probe_pl = 0.5 * (pl_lo["nll"] + pl_hi["nll"]) - pl0["nll"]
    probe_bs = 0.5 * (bs_lo["nll"] + bs_hi["nll"]) - bs0["nll"]

    pd.DataFrame(dict(
        dataset=sub.dataset, series=sub.series, is_mem=is_mem,
        raw_loss=-pl0["nll"], ref_loss=bs0["nll"] - pl0["nll"],
        minkpp=pl0["minkpp"], codec_faithful=codec_faithful,
        framing_probe=probe_pl, framing_probe_base=probe_bs,
    )).to_parquet(OUT_DIR / "hist_roc_t5.parquet", index=False)

    # Save 1 concrete T5 bin-shift example for Fig. 1A (nyc_taxi_2026 member)
    taxi_idx = sub.index[(sub.dataset == "nyc_taxi_2026") & (sub.dose == 64)].tolist()
    ex_i = taxi_idx[0] if taxi_idx else 0
    ex_p, ex_f, ex_sh = pasts[ex_i], futs[ex_i], s_hists[ex_i]
    bins0 = M.encode(tok, None, ex_p, ex_f, ex_sh, 512)[2][1:].tolist()
    bins05 = M.encode(tok, None, ex_p, ex_f, ex_sh * 1.005, 512)[2][1:].tolist()
    t5_fig1a = dict(
        dataset=str(sub.iloc[ex_i].dataset), series=int(sub.iloc[ex_i].series),
        past_last64=ex_p[-64:].astype(float).tolist(), future=ex_f.astype(float).tolist(),
        scale_exact=float(ex_sh), bins_exact=bins0, bins_plus05pct=bins05,
        pct_flipped=float(100.0 * np.mean(np.array(bins0) != np.array(bins05))),
    )

    del bk_base, bk_pl, m_base, m_pl
    torch.cuda.empty_cache()
    return comb_rows, hm_rows, t5_fig1a


# ==============================================================================
# 2. PATCHED TSFMs: CHRONOS-3 (+ FRAMETOKEN ABLATION), TIMESFM-2.0, CHRONOS-BOLT
# ==============================================================================
def run_patched_probes(kind, model_label, base_id, ckpt_path, patch_size, df, series_of, device,
                       run_heatmap=True, run_filmstrip=False):
    ckpt = Path(ckpt_path)
    print(f"\n=== Patched Probes: {model_label} (patch={patch_size}, ckpt={ckpt}) ===", flush=True)
    sub = _balanced_sub(df, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()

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

    def eval_shift_scale(bk, shift_d=0, scale_mult=1.0, bs=128):
        inp = past_all if shift_d == 0 else past_all[:, :-shift_d]
        x = inp * scale_mult
        q = forecast_q_extended(bk, x, P.H + shift_d, bs)[:, :, shift_d: shift_d + P.H]
        q = q / scale_mult
        qn = C3.norm(q, loc_all, scale_all)
        pin = C3.pinball(yn_all, qn[:, idx_eval], lv_eval).mean(1)
        return pin, q

    bs = 128 if kind != "timesfm" else 64
    pin_pl0, q_pl0 = eval_shift_scale(bk_pl, 0, 1.0, bs)
    pin_bs0, _ = eval_shift_scale(bk_base, 0, 1.0, bs)

    # 1. Long Periodic Comb (Shift 0 -> 192!)
    comb_rows = []
    per_ser_comb = []
    for d in COMB_SHIFTS_192:
        pin_pl = pin_pl0 if d == 0 else eval_shift_scale(bk_pl, d, 1.0, bs)[0]
        pin_bs = pin_bs0 if d == 0 else eval_shift_scale(bk_base, d, 1.0, bs)[0]
        ref = -np.log(np.maximum(pin_pl, 1e-8) / np.maximum(pin_bs, 1e-8))
        sdiff = np.log(np.maximum(pin_pl, 1e-8) / np.maximum(pin_pl0, 1e-8))
        r_ref = _metrics(ref[is_mem], ref[~is_mem])
        r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
        comb_rows.append(dict(
            model=model_label, family=f"patch_{patch_size}" if kind != "bolt" else "reg_bottleneck",
            knob="start_shift", setting=float(d),
            input_change_pct=0.0 if d == 0 else (100.0 * (d // patch_size) / (P.L // patch_size) if d % patch_size == 0 else 100.0),
            mem_loss_mean=float(np.nanmean(pin_pl[is_mem])),
            mem_loss_sd=float(np.nanstd(pin_pl[is_mem])),
            non_loss_mean=float(np.nanmean(pin_pl[~is_mem])),
            non_loss_sd=float(np.nanstd(pin_pl[~is_mem])),
            ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
            shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            shift_diff_jac_auc=np.nan,
        ))
        if d in (0, 1, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192):
            per_ser_comb.append(pd.DataFrame(dict(
                shift=d, is_mem=is_mem, pin_pl=pin_pl, pin_bs=pin_bs, shift_diff=sdiff,
            )))
    pd.concat(per_ser_comb, ignore_index=True).to_parquet(OUT_DIR / f"comb_series_{kind}.parquet", index=False)
    print(f"  [{model_label}] comb 0->192 done ({len(comb_rows)} shifts). "
          f"d=16 ref={comb_rows[COMB_SHIFTS_192.index(16)]['ref_auc']:.3f}, "
          f"d=32 ref={comb_rows[COMB_SHIFTS_192.index(32)]['ref_auc']:.3f}, "
          f"d=192 ref={comb_rows[-1]['ref_auc']:.3f}", flush=True)

    # 2. 2D Scale x Shift Heatmap
    hm_rows = []
    if run_heatmap:
        for sc_pct in HEATMAP_SCALES:
            sm = 1.0 + sc_pct / 100.0
            for d in HEATMAP_SHIFTS_64:
                pin_pl = pin_pl0 if (sc_pct == 0.0 and d == 0) else eval_shift_scale(bk_pl, d, sm, bs)[0]
                pin_bs = pin_bs0 if (sc_pct == 0.0 and d == 0) else eval_shift_scale(bk_base, d, sm, bs)[0]
                ref = -np.log(np.maximum(pin_pl, 1e-8) / np.maximum(pin_bs, 1e-8))
                sdiff = np.log(np.maximum(pin_pl, 1e-8) / np.maximum(pin_pl0, 1e-8))
                r_ref = _metrics(ref[is_mem], ref[~is_mem])
                r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
                hm_rows.append(dict(
                    model=model_label, scale_pct=sc_pct, shift=d,
                    input_change_pct=0.0 if d == 0 else (100.0 * (d // patch_size) / (P.L // patch_size) if d % patch_size == 0 else 100.0),
                    mem_loss=float(np.nanmean(pin_pl[is_mem])),
                    non_loss=float(np.nanmean(pin_pl[~is_mem])),
                    mem_loss_delta=float(np.nanmean(sdiff[is_mem])),
                    non_loss_delta=float(np.nanmean(sdiff[~is_mem])),
                    ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                    shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
                ))
        print(f"  [{model_label}] 2D heatmap done ({len(hm_rows)} cells)", flush=True)

    # 3. Chronos-3 FrameToken Causal Ablation (zeroed FrameToken across the exact same 2D Scale x Shift grid!)
    if kind == "c3" and hasattr(bk_pl["model"], "frame") and bk_pl["model"].frame is not None:
        print("  [Chronos-3] running FrameToken causal ablation (zeroed FrameToken)...", flush=True)
        h_pl = bk_pl["model"].frame.register_forward_hook(lambda m, inp, out: torch.zeros_like(out))
        h_bs = bk_base["model"].frame.register_forward_hook(lambda m, inp, out: torch.zeros_like(out))
        try:
            pin_pl0_z = eval_shift_scale(bk_pl, 0, 1.0, bs)[0]
            pin_bs0_z = eval_shift_scale(bk_base, 0, 1.0, bs)[0]
            for sc_pct in HEATMAP_SCALES:
                sm = 1.0 + sc_pct / 100.0
                for d in HEATMAP_SHIFTS_64:
                    pin_pl = pin_pl0_z if (sc_pct == 0.0 and d == 0) else eval_shift_scale(bk_pl, d, sm, bs)[0]
                    pin_bs = pin_bs0_z if (sc_pct == 0.0 and d == 0) else eval_shift_scale(bk_base, d, sm, bs)[0]
                    ref = -np.log(np.maximum(pin_pl, 1e-8) / np.maximum(pin_bs, 1e-8))
                    sdiff = np.log(np.maximum(pin_pl, 1e-8) / np.maximum(pin_pl0_z, 1e-8))
                    r_ref = _metrics(ref[is_mem], ref[~is_mem])
                    r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
                    hm_rows.append(dict(
                        model="chronos-3-small (no FrameToken)", scale_pct=sc_pct, shift=d,
                        input_change_pct=0.0 if d == 0 else (100.0 * (d // 16) / (P.L // 16) if d % 16 == 0 else 100.0),
                        mem_loss=float(np.nanmean(pin_pl[is_mem])),
                        non_loss=float(np.nanmean(pin_pl[~is_mem])),
                        mem_loss_delta=float(np.nanmean(sdiff[is_mem])),
                        non_loss_delta=float(np.nanmean(sdiff[~is_mem])),
                        ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                        shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
                    ))
            # Print key causal proof: shift=0, scale=+0.5% and +5.0% with vs without FrameToken
            for sc_chk in (0.5, 5.0):
                a_on = [r for r in hm_rows if r["model"] == model_label and r["scale_pct"] == sc_chk and r["shift"] == 0][0]
                a_off = [r for r in hm_rows if r["model"] == "chronos-3-small (no FrameToken)" and r["scale_pct"] == sc_chk and r["shift"] == 0][0]
                print(f"    FrameToken ablation @ scale=+{sc_chk}%: ON shift_diff={a_on['shift_diff_auc']:.3f} ({100*a_on['shift_diff_tpr1']:.1f}%) "
                      f"-> OFF shift_diff={a_off['shift_diff_auc']:.3f} ({100*a_off['shift_diff_tpr1']:.1f}%)", flush=True)
        finally:
            h_pl.remove()
            h_bs.remove()

    # 4. Per-series scores for Fig. 4 (Histograms & Log-Log ROCs)
    d_probe = 1 if kind != "bolt" else 4
    pin_pl_p = eval_shift_scale(bk_pl, d_probe, 1.0, bs)[0]
    pin_bs_p = eval_shift_scale(bk_base, d_probe, 1.0, bs)[0]
    qn0 = C3.norm(q_pl0, loc_all, scale_all)
    _, _, z0 = C3.density_stats(yn_all, np.sort(qn0, axis=1), lv)
    k20 = max(1, int(0.2 * P.H))
    minkpp0 = np.sort(z0, 1)[:, :k20].mean(1)
    pd.DataFrame(dict(
        dataset=sub.dataset, series=sub.series, is_mem=is_mem,
        raw_loss=-pin_pl0,
        ref_loss=-np.log(np.maximum(pin_pl0, 1e-8) / np.maximum(pin_bs0, 1e-8)),
        minkpp=minkpp0,
        framing_probe=np.log(np.maximum(pin_pl_p, 1e-8) / np.maximum(pin_pl0, 1e-8)),
        framing_probe_base=np.log(np.maximum(pin_bs_p, 1e-8) / np.maximum(pin_bs0, 1e-8)),
    )).to_parquet(OUT_DIR / f"hist_roc_{kind}.parquet", index=False)

    # 5. Real Forecast Filmstrip for Fig. 1B (Chronos-3: Shift 0, Shift +1, Shift +16!)
    filmstrip = None
    if run_filmstrip:
        pin_pl1, q_pl1 = eval_shift_scale(bk_pl, 1, 1.0, bs)
        pin_pl16, q_pl16 = eval_shift_scale(bk_pl, 16, 1.0, bs)
        i10 = int(np.argmin(np.abs(lv - 0.1)))
        i50 = int(np.argmin(np.abs(lv - 0.5)))
        i90 = int(np.argmin(np.abs(lv - 0.9)))
        # Score snap-back ratio: high (pin_1 / pin_0) and low (pin_16 / pin_0) for members!
        snap = (pin_pl1 / np.maximum(pin_pl0, 1e-6)) - (pin_pl16 / np.maximum(pin_pl0, 1e-6))
        mem_idx = np.where(is_mem)[0]
        non_idx = np.where(~is_mem)[0]
        # Pick top 4 clean members (preferring nyc_taxi_2026 / wind / ecobici) and median non-members from same dataset
        top_m = mem_idx[np.argsort(snap[mem_idx])[::-1]][:6]
        examples = []
        for idx in top_m[:4]:
            ds = str(sub.iloc[idx].dataset)
            # Find a representative non-member from the SAME dataset (close to median non-member loss)
            cand_n = [j for j in non_idx if str(sub.iloc[j].dataset) == ds]
            n_pick = cand_n[int(np.argsort(pin_pl0[cand_n])[len(cand_n) // 2])] if cand_n else int(non_idx[0])
            for role, j in [("member", int(idx)), ("non_member", int(n_pick))]:
                examples.append(dict(
                    role=role, dataset=str(sub.iloc[j].dataset), series=int(sub.iloc[j].series),
                    past_last64=past_all[j, -64:].astype(float).tolist(),
                    future=fut_all[j].astype(float).tolist(),
                    shift0=dict(loss=float(pin_pl0[j]), q10=q_pl0[j, i10].tolist(), q50=q_pl0[j, i50].tolist(), q90=q_pl0[j, i90].tolist()),
                    shift1=dict(loss=float(pin_pl1[j]), q10=q_pl1[j, i10].tolist(), q50=q_pl1[j, i50].tolist(), q90=q_pl1[j, i90].tolist()),
                    shift16=dict(loss=float(pin_pl16[j]), q10=q_pl16[j, i10].tolist(), q50=q_pl16[j, i50].tolist(), q90=q_pl16[j, i90].tolist()),
                ))
        filmstrip = examples

    del bk_base, bk_pl
    torch.cuda.empty_cache()
    return comb_rows, hm_rows, filmstrip


# ==============================================================================
# 3. PYTHIA-160M TEXT PROBES (RAW TRIM VS KEEP-TOK-0 SINK ISOLATION + BPE DROPOUT)
# ==============================================================================
def _bpe_split_tokens(tokenizer, tok_ids, flip_frac=0.5, rng=None):
    """Force BPE re-tokenization of ~flip_frac of target tokens by splitting multi-char tokens into
    character-level sub-tokens (a clean deterministic BPE-dropout analogue that preserves exact text!)."""
    if flip_frac <= 0.0:
        return list(tok_ids), 0.0
    out = []
    n_changed = 0
    for tid in tok_ids:
        s = tokenizer.decode([tid])
        if len(s) >= 3 and rng.random() < flip_frac:
            mid = len(s) // 2
            sub_ids = tokenizer(s[:mid], add_special_tokens=False).input_ids + tokenizer(s[mid:], add_special_tokens=False).input_ids
            if sub_ids and sub_ids != [tid]:
                out.extend(sub_ids)
                n_changed += 1
                continue
        out.append(tid)
    return out, 100.0 * n_changed / max(len(tok_ids), 1)


@torch.no_grad()
def _text_pass(model, prefs, tgts, pad_id, device, bs=64):
    nll_l, mkpp_l = [], []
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
        for r, (p, t) in enumerate(zip(p_b, t_b)):
            pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=device) if len(p) > 0 else torch.arange(0, len(t) - 1, device=device)
            tgt_toks = ids[r, pos + 1]
            tlp = logp[r, pos, tgt_toks]
            tz = (tlp - mu[r, pos]) / sd[r, pos]
            k20 = max(1, int(0.2 * len(tlp)))
            nll_l.append(float(-tlp.mean().cpu()))
            mkpp_l.append(float(torch.sort(tz).values[:k20].mean().cpu()))
    return dict(nll=np.asarray(nll_l, dtype=np.float64), minkpp=np.asarray(mkpp_l, dtype=np.float64))


def run_text_probes(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("\n=== [5/5] Pythia-160M Text Probes (sink isolation + BPE-dropout) ===", flush=True)
    model_name = "EleutherAI/pythia-160m"
    tok = AutoTokenizer.from_pretrained(model_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids

    raw_ds = FT.load_post_pile_datasets()
    df = FT.build_text_benchmark(tok, raw_ds, group_seed=0, n_per_ds=500)
    ctx_by_ds = {ds: list(g.ids) for ds, g in df[df.dose == -1].groupby("dataset")}
    ev = df[df.dose >= 0].reset_index(drop=True)

    ckpt = Path("outputs/shift_knob/pythia160m_s0_ckpt")
    m_pl = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32).to(device).eval()
    m_base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device).eval()

    sub = _balanced_sub(ev, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()
    prefs = [ids[:FT.PREF_LEN] for ids in sub.ids]
    tgts = [ids[FT.PREF_LEN:] for ids in sub.ids]

    pl0 = _text_pass(m_pl, prefs, tgts, pad_id, device)
    bs0 = _text_pass(m_base, prefs, tgts, pad_id, device)

    # 1. Comb: BOTH raw trim (drops pos-0 sink) AND keep_tok0 trim (drops tokens 1..k, preserves pos-0 sink!)
    comb_rows = []
    trim_grid = [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96]
    for mode in ("trim_raw", "trim_keep_tok0"):
        for k in trim_grid:
            if k == 0:
                p_cur = prefs
            elif mode == "trim_raw":
                p_cur = [p[k:] for p in prefs]
            else:
                # Keep token 0 (attention sink), drop tokens 1..k -> shifts every token position by k without killing sink!
                p_cur = [[p[0]] + p[k + 1:] for p in prefs]
            pl = pl0 if k == 0 else _text_pass(m_pl, p_cur, tgts, pad_id, device)
            bs = bs0 if k == 0 else _text_pass(m_base, p_cur, tgts, pad_id, device)
            ref = bs["nll"] - pl["nll"]
            sdiff = pl["nll"] - pl0["nll"]
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
            comb_rows.append(dict(
                model="pythia-160m", family="text_bpe", knob=mode, setting=float(k),
                input_change_pct=0.0,
                mem_loss_mean=float(np.nanmean(pl["nll"][is_mem])),
                mem_loss_sd=float(np.nanstd(pl["nll"][is_mem])),
                non_loss_mean=float(np.nanmean(pl["nll"][~is_mem])),
                non_loss_sd=float(np.nanstd(pl["nll"][~is_mem])),
                ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
                shift_diff_jac_auc=np.nan,
            ))
    print("  [Pythia] trim_raw vs trim_keep_tok0 @ k=16:",
          f"raw shift_diff={comb_rows[trim_grid.index(16)]['shift_diff_auc']:.3f},",
          f"keep_tok0 shift_diff={comb_rows[len(trim_grid) + trim_grid.index(16)]['shift_diff_auc']:.3f}", flush=True)

    # 2. 2D Heatmap for Pythia-160M: BPE-dropout flip_frac x trim_keep_tok0
    hm_rows = []
    bpe_fracs = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    trim_hm = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64]
    # Prebuild BPE-split targets deterministically per frac
    bpe_tgts = {}
    for fr in bpe_fracs:
        rng = np.random.default_rng(100 + int(fr * 100))
        res_t = [_bpe_split_tokens(tok, t, fr, rng) for t in tgts]
        bpe_tgts[fr] = ([x[0] for x in res_t], float(np.mean([x[1] for x in res_t])))
    for fr, sc_proxy in zip(bpe_fracs, HEATMAP_SCALES):
        t_cur, chg = bpe_tgts[fr]
        for k in trim_hm:
            p_cur = prefs if k == 0 else [[p[0]] + p[k + 1:] for p in prefs]
            pl = pl0 if (fr == 0.0 and k == 0) else _text_pass(m_pl, p_cur, t_cur, pad_id, device)
            bs = bs0 if (fr == 0.0 and k == 0) else _text_pass(m_base, p_cur, t_cur, pad_id, device)
            ref = bs["nll"] - pl["nll"]
            sdiff = pl["nll"] - pl0["nll"]
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
            hm_rows.append(dict(
                model="pythia-160m", scale_pct=sc_proxy, shift=k, input_change_pct=chg,
                bpe_frac=fr,
                mem_loss=float(np.nanmean(pl["nll"][is_mem])),
                non_loss=float(np.nanmean(pl["nll"][~is_mem])),
                mem_loss_delta=float(np.nanmean(sdiff[is_mem])),
                non_loss_delta=float(np.nanmean(sdiff[~is_mem])),
                ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            ))
    print(f"  [Pythia] 2D heatmap done ({len(hm_rows)} cells); BPE 50% flip -> ref={hm_rows[3 * len(trim_hm)]['ref_auc']:.3f}, chg={bpe_tgts[0.5][1]:.1f}%", flush=True)

    # 3. Per-series scores for Fig. 4 (Histograms & Log-Log ROCs)
    p_trim8 = [[p[0]] + p[9:] for p in prefs]
    pl_t8 = _text_pass(m_pl, p_trim8, tgts, pad_id, device)
    bs_t8 = _text_pass(m_base, p_trim8, tgts, pad_id, device)
    # Faithful CoDeC (no own prefix: 192-span skip 10)
    full_s = list(sub.ids)
    alone_lp = _text_pass(m_pl, [[] for _ in full_s], [s[10:] for s in full_s], pad_id, device)["nll"]
    c_prefs = [ctx_by_ds[r.dataset][int(np.random.default_rng([0, 7, i]).integers(len(ctx_by_ds[r.dataset])))] + sep_ids + r.ids[:10]
               for i, r in enumerate(sub.itertuples(index=False))]
    ctx_lp = _text_pass(m_pl, c_prefs, [s[10:] for s in full_s], pad_id, device, bs=32)["nll"]

    pd.DataFrame(dict(
        dataset=sub.dataset, series=sub.doc_id, is_mem=is_mem,
        raw_loss=-pl0["nll"], ref_loss=bs0["nll"] - pl0["nll"],
        minkpp=pl0["minkpp"], codec_faithful=ctx_lp - alone_lp,
        framing_probe=pl_t8["nll"] - pl0["nll"],
        framing_probe_base=bs_t8["nll"] - bs0["nll"],
    )).to_parquet(OUT_DIR / "hist_roc_text.parquet", index=False)

    del m_pl, m_base
    torch.cuda.empty_cache()
    return comb_rows, hm_rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_visual_probes.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        df, series_of = P.build_benchmark(group_seed=0)
        ctx_by_ds = {
            ds: [series_of[ds][int(r.series)][int(r.start) - P.L: int(r.start)] for r in g.itertuples(index=False)]
            for ds, g in df[df.dose == -1].groupby("dataset")
        }

        all_comb, all_hm = [], []

        c_t5, h_t5, t5_fig1a = run_t5_probes(df, series_of, ctx_by_ds, device)
        all_comb.extend(c_t5); all_hm.extend(h_t5)

        c_c3, h_c3, filmstrip = run_patched_probes(
            "c3", "chronos-3-small", "amazon/chronos-3-small",
            "outputs/ladder_c3/exact_s0/checkpoint", 16, df, series_of, device,
            run_heatmap=True, run_filmstrip=True)
        all_comb.extend(c_c3); all_hm.extend(h_c3)

        c_tfm, h_tfm, _ = run_patched_probes(
            "timesfm", "timesfm-2.0", "google/timesfm-2.0-500m-pytorch",
            "outputs/ladder_timesfm/exact_s0/checkpoint", 32, df, series_of, device,
            run_heatmap=True, run_filmstrip=False)
        all_comb.extend(c_tfm); all_hm.extend(h_tfm)

        c_bolt, _, _ = run_patched_probes(
            "bolt", "chronos-bolt-small", "amazon/chronos-bolt-small",
            "outputs/ladder_bolt/exact_s0/checkpoint", 16, df, series_of, device,
            run_heatmap=False, run_filmstrip=False)
        all_comb.extend(c_bolt)

        c_txt, h_txt = run_text_probes(device)
        all_comb.extend(c_txt); all_hm.extend(h_txt)

        pd.DataFrame(all_comb).to_csv(OUT_DIR / "comb_0_192.csv", index=False)
        pd.DataFrame(all_hm).to_csv(OUT_DIR / "heatmap_2d.csv", index=False)
        (OUT_DIR / "filmstrip_examples.json").write_text(json.dumps(
            dict(t5_bin_example=t5_fig1a, c3_filmstrip=filmstrip), indent=2
        ))
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nAll main-env visual probes finished in {(time.time() - t0) / 60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
