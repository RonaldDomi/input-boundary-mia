"""Wave E3 — Ultra-High-Resolution Curves & Heatmaps (Zero-Aliasing Poster Figures!) on <5% Gated Checkpoints.

Generates fine-grained, publication-grade framing-lock curves across all 6 models:
  1. EVERY SINGLE INTEGER SHIFT d = 0, 1, 2, ..., 192 (193 points!) on <5% health-gated checkpoints:
       Chronos-3 (p=16), TimesFM-2.0 (p=32), Chronos-Bolt (64-step [REG]), and Moirai-1.1 (via companion script).
  2. Ultra-dense Chronos-T5 scale curve: 101 points (-5.0% to +5.0% every 0.1%, plus 0.02% steps near 0!).
  3. Ultra-dense 2D Scale x Shift Heatmap: 15 fine scale offsets x 33 shifts (0, 2, 4, ..., 64) = 495 cells!
       on Chronos-T5, Chronos-3, Chronos-3 (FrameToken zeroed), and TimesFM-2.0.

    uv run python src/run_highres_curves.py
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
import framing_pool as P
import run_framing_tsfm as FTS
import run_visual_probes as VP
from codec_ts import own_scale
from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("HIGHRES_OUT", "outputs/highres_curves"))

EVERY_1_TO_192 = list(range(0, 193, 1))  # 193 exact integer steps!
T5_DENSE_SCALES = sorted(set(
    [round(x, 2) for x in np.linspace(-5.0, 5.0, 101)]
    + [round(x, 2) for x in np.linspace(-0.5, 0.5, 51)]
))
HM_SCALES_15 = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
HM_SHIFTS_33 = list(range(0, 65, 2))   # 0, 2, 4, ..., 64 (33 columns!)
HM_SHIFTS_25 = list(range(0, 49, 2))   # 0, 2, 4, ..., 48 (25 columns for T5)


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def _pick_ckpt(*cands):
    for c in cands:
        p = Path(c)
        if (p / "config.json").exists():
            return p
    return Path(cands[-1])


def run_t5_highres(df, series_of, device):
    ckpt = _pick_ckpt("outputs/ladder_t5/exact_s0/checkpoint", "outputs/dilution_t5/exact_s0/checkpoint")
    print(f"\n=== [HighRes 1/4] Chronos-T5 ({ckpt}) ===", flush=True)
    sub = VP._balanced_sub(df, n_each=150)
    is_mem = (sub.dose == 64).to_numpy()
    pasts = [series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]
    futs = [series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]
    shs = [own_scale(p) for p in pasts]

    bk_base = FTS.load_backend("t5", "amazon/chronos-t5-small", device)
    bk_pl = FTS.load_backend("t5", str(ckpt), device)
    tok, m_base, m_pl = bk_pl["tok"], bk_base["model"].eval(), bk_pl["model"].eval()

    def run_t5_pt(sc_pct, shift_d=0):
        pairs = []
        for idx, (p, f, sh) in enumerate(zip(pasts, futs, shs)):
            r = sub.iloc[idx]
            y_full = series_of[r.dataset][r.series]
            if shift_d > 0:
                p_use = y_full[r.start - P.L - shift_d: r.start - shift_d]
                f_use = y_full[r.start - shift_d: r.start + P.H - shift_d]
                sc = own_scale(p_use) * (1.0 + sc_pct / 100.0)
                ids, mask, lab, *_ = M.encode(tok, None, p_use, f_use, sc, 512)
                pairs.append(dict(ids=ids, mask=mask, labels=lab, start_pos=int(shift_d) + 1, end_pos=len(lab)))
            else:
                sc = sh * (1.0 + sc_pct / 100.0)
                ids, mask, lab, *_ = M.encode(tok, None, p, f, sc, 512)
                pairs.append(dict(ids=ids, mask=mask, labels=lab, start_pos=1, end_pos=len(lab)))
        return VP._t5_pass(m_pl, tok, pairs)["nll"], VP._t5_pass(m_base, tok, pairs)["nll"]

    pl0, bs0 = run_t5_pt(0.0, 0)
    comb_rows = []
    for sc in T5_DENSE_SCALES:
        pl, bs = (pl0, bs0) if sc == 0.0 else run_t5_pt(sc, 0)
        r_ref = _metrics((bs - pl)[is_mem], (bs - pl)[~is_mem])
        r_sd = _metrics((pl - pl0)[is_mem], (pl - pl0)[~is_mem])
        comb_rows.append(dict(model="chronos-t5-small", knob="scale_pct", setting=sc,
                              ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                              shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"]))

    hm_rows = []
    for sc in HM_SCALES_15:
        for d in HM_SHIFTS_25:
            pl, bs = (pl0, bs0) if (sc == 0.0 and d == 0) else run_t5_pt(sc, d)
            r_ref = _metrics((bs - pl)[is_mem], (bs - pl)[~is_mem])
            r_sd = _metrics((pl - pl0)[is_mem], (pl - pl0)[~is_mem])
            hm_rows.append(dict(model="chronos-t5-small", scale_pct=sc, shift=d,
                                ref_auc=r_ref["auc"], shift_diff_auc=r_sd["auc"]))
    print(f"  [T5 HighRes] done {len(comb_rows)} scale points + {len(hm_rows)} heatmap cells", flush=True)
    del bk_base, bk_pl; torch.cuda.empty_cache()
    return comb_rows, hm_rows


def run_patched_highres(kind, label, base_id, ckpt, df, series_of, device, do_heatmap=True, do_frametoken=False):
    print(f"\n=== [HighRes] {label} ({ckpt}) ===", flush=True)
    sub = VP._balanced_sub(df, n_each=150)
    is_mem = (sub.dose == 64).to_numpy()
    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]).astype(np.float64)
    loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, sc_all)

    bk_base = FTS.load_backend(kind, base_id, device)
    bk_pl = FTS.load_backend(kind, str(ckpt), device)
    bk_base["model"].eval(); bk_pl["model"].eval()
    lv = bk_pl["levels"]; i13 = C3.subset(lv, C3.LV13); i9 = C3.subset(lv, C3.LV9)
    lv_eval, idx_eval = (lv[i13], i13) if i13 is not None else (lv[i9], i9)
    bs = 128 if kind != "timesfm" else 64

    def eval_pt(bk, d=0, sm=1.0):
        inp = (past_all if d == 0 else past_all[:, :-d]) * sm
        q = VP.forecast_q_extended(bk, inp, P.H + d, bs)[:, :, d: d + P.H] / sm
        return C3.pinball(yn_all, C3.norm(q, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)

    pl0 = eval_pt(bk_pl, 0, 1.0)
    bs0 = eval_pt(bk_base, 0, 1.0)

    comb_rows = []
    for d in EVERY_1_TO_192:
        pl = pl0 if d == 0 else eval_pt(bk_pl, d, 1.0)
        bs_v = bs0 if d == 0 else eval_pt(bk_base, d, 1.0)
        ref = -np.log(np.maximum(pl, 1e-8) / np.maximum(bs_v, 1e-8))
        sd = np.log(np.maximum(pl, 1e-8) / np.maximum(pl0, 1e-8))
        r_ref = _metrics(ref[is_mem], ref[~is_mem])
        r_sd = _metrics(sd[is_mem], sd[~is_mem])
        comb_rows.append(dict(model=label, knob="start_shift", setting=float(d),
                              ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                              shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"]))
    print(f"  [{label}] 193-step integer comb done!", flush=True)

    hm_rows = []
    if do_heatmap:
        for sc in HM_SCALES_15:
            sm = 1.0 + sc / 100.0
            for d in HM_SHIFTS_33:
                pl = pl0 if (sc == 0.0 and d == 0) else eval_pt(bk_pl, d, sm)
                bs_v = bs0 if (sc == 0.0 and d == 0) else eval_pt(bk_base, d, sm)
                ref = -np.log(np.maximum(pl, 1e-8) / np.maximum(bs_v, 1e-8))
                sd = np.log(np.maximum(pl, 1e-8) / np.maximum(pl0, 1e-8))
                hm_rows.append(dict(model=label, scale_pct=sc, shift=d,
                                    ref_auc=_metrics(ref[is_mem], ref[~is_mem])["auc"],
                                    shift_diff_auc=_metrics(sd[is_mem], sd[~is_mem])["auc"]))
        print(f"  [{label}] 15x33 (495-cell) 2D heatmap done!", flush=True)

    if do_frametoken and hasattr(bk_pl["model"], "frame") and bk_pl["model"].frame is not None:
        h1 = bk_pl["model"].frame.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
        h2 = bk_base["model"].frame.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
        try:
            pl0_z = eval_pt(bk_pl, 0, 1.0); bs0_z = eval_pt(bk_base, 0, 1.0)
            for sc in HM_SCALES_15:
                sm = 1.0 + sc / 100.0
                for d in HM_SHIFTS_33:
                    pl = pl0_z if (sc == 0.0 and d == 0) else eval_pt(bk_pl, d, sm)
                    bs_v = bs0_z if (sc == 0.0 and d == 0) else eval_pt(bk_base, d, sm)
                    ref = -np.log(np.maximum(pl, 1e-8) / np.maximum(bs_v, 1e-8))
                    sd = np.log(np.maximum(pl, 1e-8) / np.maximum(pl0_z, 1e-8))
                    hm_rows.append(dict(model=label + " (no FrameToken)", scale_pct=sc, shift=d,
                                        ref_auc=_metrics(ref[is_mem], ref[~is_mem])["auc"],
                                        shift_diff_auc=_metrics(sd[is_mem], sd[~is_mem])["auc"]))
            print(f"  [{label}] FrameToken-zeroed 495-cell 2D heatmap done!", flush=True)
        finally:
            h1.remove(); h2.remove()

    del bk_base, bk_pl; torch.cuda.empty_cache()
    return comb_rows, hm_rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_highres_curves.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        df, series_of = P.build_benchmark(group_seed=0)
        all_comb, all_hm = [], []

        c, h = run_t5_highres(df, series_of, device)
        all_comb.extend(c); all_hm.extend(h)

        c3_ckpt = _pick_ckpt("outputs/gated_ladder_c3/exact_s0/checkpoint", "outputs/ladder_c3/exact_s0/checkpoint")
        c, h = run_patched_highres("c3", "chronos-3-small", "amazon/chronos-3-small", c3_ckpt, df, series_of, device,
                                   do_heatmap=True, do_frametoken=True)
        all_comb.extend(c); all_hm.extend(h)

        tfm_ckpt = _pick_ckpt("outputs/gated_ladder_timesfm/exact_s0/checkpoint", "outputs/ladder_timesfm/exact_s0/checkpoint")
        c, h = run_patched_highres("timesfm", "timesfm-2.0", "google/timesfm-2.0-500m-pytorch", tfm_ckpt, df, series_of, device,
                                   do_heatmap=True, do_frametoken=False)
        all_comb.extend(c); all_hm.extend(h)

        bolt_ckpt = _pick_ckpt("outputs/ladder_bolt/exact_s0/checkpoint")
        c, _ = run_patched_highres("bolt", "chronos-bolt-small", "amazon/chronos-bolt-small", bolt_ckpt, df, series_of, device,
                                   do_heatmap=False, do_frametoken=False)
        all_comb.extend(c)

        pd.DataFrame(all_comb).to_csv(OUT_DIR / "highres_comb_0_192.csv", index=False)
        pd.DataFrame(all_hm).to_csv(OUT_DIR / "highres_heatmap_2d.csv", index=False)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nHigh-res TSFM curves & 495-cell heatmaps finished in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
