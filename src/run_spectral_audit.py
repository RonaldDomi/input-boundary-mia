"""Wave D2 — Phase-Blind Spectral Auditing (FFT @ 1/P), Low-Dose Power Boost, & Real Benchmark Contamination.

Closes Weakpoints #2 (unknown start s) and #3 (low-copy 1 & 4 doses):
  1. Phase-Blind Spectral Comb Auditing across ALL doses {0, 1, 4, 16, 64} on Chronos-3 (p=16) and
     TimesFM-2.0 (p=32):
       - Auditor starts at an UNKNOWN random offset s_blind = s - u (u ~ Unif[0..P-1]).
       - Sweeps K = 2*P consecutive window shifts (32 for C3, 64 for TimesFM) -> NO knowledge of s!
       - Computes:
           (a) spectral_snr : DFT power at exact architecture frequency f = 1/P divided by mean non-DC power
           (b) min_vs_med   : median(loss) - min(loss) over the P phases (phase-blind!)
           (c) single_shift : baseline single +1 shift (needs known s!)
           (d) phase_acc    : % of members where argmin_{d in 0..P-1} recovers the EXACT secret phase u = s mod P!
  2. Real-World Benchmark Contamination Simulation (NO synthetic planting!):
       - Standard 3-epoch and 5-epoch AdamW fine-tuning of Chronos-3-small on real public benchmark splits
         (half of ETTh1 + M4-hourly + 2026 twin series as contaminated, half held out cleanly).
       - Runs Phase-Blind Spectral Auditing with ZERO reference model and ZERO knowledge of the split origin!

    uv run python src/run_spectral_audit.py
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
import run_framing_tsfm as FTS
from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("SPECTRAL_AUDIT_OUT", "outputs/spectral_audit"))


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def spectral_comb_scores(loss_mat, period):
    """Given per-series loss curves loss_mat of shape (N, K) where K = 2*period (or 3*period):
    Computes strictly phase-blind scores (requiring ZERO knowledge of training start s!):
      - spectral_snr : DFT power at fundamental frequency k = K // period (period P) normalized by median power
      - min_vs_med   : log(median(loss) / min(loss)) over the first period phases
      - fold_drop    : fold loss_mat mod P into (N, P) mean profile, return median(profile) - min(profile)
      - pred_phase   : argmin over 0..P-1 (estimated secret training phase!)
    """
    N, K = loss_mat.shape
    # Detrend linear horizon slope per series so DC / slow drift does not leak into FFT!
    t = np.arange(K, dtype=np.float64)
    t_c = t - t.mean()
    log_l = np.log(np.maximum(loss_mat, 1e-8))
    slope = (log_l * t_c[None, :]).sum(axis=1, keepdims=True) / (t_c ** 2).sum()
    detr = log_l - log_l.mean(axis=1, keepdims=True) - slope * t_c[None, :]

    spec = np.abs(np.fft.rfft(detr, axis=1)) ** 2  # (N, K//2 + 1)
    k_fund = K // period
    # Sum fundamental + 2nd harmonic (comb teeth have strong harmonics at 1/P, 2/P!)
    harm_bins = [h * k_fund for h in (1, 2) if h * k_fund < spec.shape[1]]
    sig_pow = spec[:, harm_bins].sum(axis=1)
    bg_mask = np.ones(spec.shape[1], dtype=bool)
    bg_mask[0] = False
    for hb in harm_bins:
        bg_mask[hb] = False
    bg_pow = np.maximum(spec[:, bg_mask].mean(axis=1), 1e-12)
    snr = np.log1p(sig_pow / bg_pow)

    # Fold modulo P across the K/P cycles -> clean P-bin phase profile!
    n_cyc = K // period
    prof = detr[:, :n_cyc * period].reshape(N, n_cyc, period).mean(axis=1)  # (N, P)
    fold_drop = np.median(prof, axis=1) - prof.min(axis=1)
    pred_phase = np.argmin(prof, axis=1)
    min_vs_med = np.median(log_l[:, :period], axis=1) - log_l[:, :period].min(axis=1)
    return dict(spectral_snr=snr, fold_drop=fold_drop, min_vs_med=min_vs_med, pred_phase=pred_phase)


def eval_phase_blind_model(kind, model_label, base_id, ckpt_path, period, df, series_of, device):
    print(f"\n=== Phase-Blind Spectral Audit: {model_label} (P={period}, ckpt={ckpt_path}) ===", flush=True)
    # Sample balanced across ALL doses {0, 1, 4, 16, 64} (up to 150 per dose!)
    rng = np.random.default_rng(77)
    parts = []
    for d in [0, 1, 4, 16, 64]:
        g = df[df.dose == d]
        if len(g) > 150:
            g = g.iloc[rng.choice(len(g), 150, replace=False)]
        parts.append(g)
    sub = pd.concat(parts, ignore_index=True)

    # Assign each series a SECRET random offset u ~ Unif[0..P-1] so the auditor NEVER knows exact s!
    # We evaluate shifts d = 0 .. K-1 starting from s_blind = s + u -> so exact training start s sits at
    # shift index d = u (and u + P, u + 2P) inside the auditor's blind sweep!
    # Wait: s + u <= len(y) - H - MARGIN + P stays strictly in bounds since MARGIN = 64 >= P!
    K = 3 * period if period == 16 else 2 * period  # 48 shifts for C3 (3 cycles), 64 shifts for TimesFM (2 cycles)
    u_secret = rng.integers(0, period, size=len(sub))

    past_blind = np.stack([
        series_of[r.dataset][r.series][r.start + int(u) - P.L: r.start + int(u)]
        for r, u in zip(sub.itertuples(index=False), u_secret)
    ]).astype(np.float32)
    fut_blind = np.stack([
        series_of[r.dataset][r.series][r.start + int(u): r.start + int(u) + P.H]
        for r, u in zip(sub.itertuples(index=False), u_secret)
    ]).astype(np.float64)
    loc_b, sc_b = C3.loc_scale(past_blind.astype(np.float64))
    yn_b = C3.norm(fut_blind, loc_b, sc_b)

    # Also exact known-s windows for apples-to-apples comparison against single-shift (+1)
    past_exact = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start]
                           for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_exact = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H]
                          for r in sub.itertuples(index=False)]).astype(np.float64)
    loc_e, sc_e = C3.loc_scale(past_exact.astype(np.float64))
    yn_e = C3.norm(fut_exact, loc_e, sc_e)

    bk = FTS.load_backend(kind, str(ckpt_path), device)
    bk["model"].eval()
    lv = bk["levels"]
    i13 = C3.subset(lv, C3.LV13); i9 = C3.subset(lv, C3.LV9)
    lv_eval, idx_eval = (lv[i13], i13) if i13 is not None else (lv[i9], i9)
    bs = 128 if kind != "timesfm" else 64

    # 1. Known-s baseline: raw_loss & single +1 shift
    q_e0 = FTS._forecast_q(bk, past_exact, P.H, bs)
    l_e0 = C3.pinball(yn_e, C3.norm(q_e0, loc_e, sc_e)[:, idx_eval], lv_eval).mean(1)
    q_e1 = FTS._forecast_q(bk, past_exact[:, :-1], P.H + 1, bs)[:, :, 1: 1 + P.H]
    l_e1 = C3.pinball(yn_e, C3.norm(q_e1, loc_e, sc_e)[:, idx_eval], lv_eval).mean(1)
    known_shift1 = np.log(np.maximum(l_e1, 1e-8) / np.maximum(l_e0, 1e-8))

    # 2. Blind sweep: d = 0 .. K-1 from s_blind (scoring exact same fut_blind with context past_blind[:, :-d])
    loss_mat = np.empty((len(sub), K), dtype=np.float64)
    for d in range(K):
        inp = past_blind if d == 0 else past_blind[:, :-d]
        q = FTS._forecast_q(bk, inp, P.H + d, bs)[:, :, d: d + P.H]
        loss_mat[:, d] = C3.pinball(yn_b, C3.norm(q, loc_b, sc_b)[:, idx_eval], lv_eval).mean(1)

    sc_dict = spectral_comb_scores(loss_mat, period)
    # Also test base model (negative control: must be ~0.50 AUC and ~1/P phase accuracy!)
    bk_base = FTS.load_backend(kind, base_id, device)
    bk_base["model"].eval()
    loss_mat_base = np.empty((len(sub), K), dtype=np.float64)
    for d in range(K):
        inp = past_blind if d == 0 else past_blind[:, :-d]
        q = FTS._forecast_q(bk_base, inp, P.H + d, bs)[:, :, d: d + P.H]
        loss_mat_base[:, d] = C3.pinball(yn_b, C3.norm(q, loc_b, sc_b)[:, idx_eval], lv_eval).mean(1)
    sc_base = spectral_comb_scores(loss_mat_base, period)

    rows = []
    d0 = (sub.dose == 0).to_numpy()
    for dose_k in [1, 4, 16, 64]:
        dm = (sub.dose == dose_k).to_numpy()
        phase_acc = float((sc_dict["pred_phase"][dm] == u_secret[dm]).mean())
        phase_acc_base = float((sc_base["pred_phase"][dm] == u_secret[dm]).mean())
        for name, arr in [
            ("raw_loss_known_s", -l_e0),
            ("single_shift1_known_s", known_shift1),
            ("blind_spectral_snr", sc_dict["spectral_snr"]),
            ("blind_fold_drop", sc_dict["fold_drop"]),
            ("blind_min_vs_med", sc_dict["min_vs_med"]),
            ("blind_spectral_snr_base", sc_base["spectral_snr"]),
            ("blind_fold_drop_base", sc_base["fold_drop"]),
        ]:
            r = _metrics(arr[dm], arr[d0])
            rows.append(dict(
                experiment="phase_blind_ladder", model=model_label, period=period, dose=dose_k,
                score=name, auc=r["auc"], tpr1=r["tpr1"],
                phase_acc=phase_acc if "base" not in name else phase_acc_base,
                phase_chance=1.0 / period,
            ))
        print(f"  [{model_label} dose={dose_k:2d}] known_shift1={rows[-6]['auc']:.3f} ({100*rows[-6]['tpr1']:4.1f}%) | "
              f"BLIND_fold={rows[-4]['auc']:.3f} ({100*rows[-4]['tpr1']:4.1f}%) | "
              f"BLIND_fft={rows[-5]['auc']:.3f} | phase_acc={100*phase_acc:4.1f}% (chance {100/period:.1f}%)", flush=True)

    del bk, bk_base; torch.cuda.empty_cache()
    return rows


# ==============================================================================
# PART B: REAL-WORLD BENCHMARK CONTAMINATION (STANDARD 3 & 5 EPOCH FINE-TUNING!)
# ==============================================================================
def run_real_benchmark_contamination(df, series_of, bg_pools, device):
    print("\n=== Part B: Real-World Benchmark Contamination (3 & 5 Epochs Standard Fine-Tuning) ===", flush=True)
    # Take 400 independent 2026 series, split 50/50 into 200 contaminated ("leaked benchmark") vs 200 clean
    rng = np.random.default_rng(999)
    pool = df[df.dose >= 0].drop_duplicates("unit").sample(n=400, random_state=999).reset_index(drop=True)
    is_contam = np.zeros(len(pool), dtype=bool)
    is_contam[:200] = True

    # Standard benchmark windows (start = r.start, fixed benchmark split!)
    p_cont = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in pool[is_contam].itertuples(index=False)]).astype(np.float32)
    f_cont = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in pool[is_contam].itertuples(index=False)]).astype(np.float32)

    # Auditor uses UNKNOWN blind offset u ~ Unif[0..15] on all 400 series!
    period, K = 16, 48
    u_secret = rng.integers(0, period, size=len(pool))
    past_b = np.stack([series_of[r.dataset][r.series][r.start + int(u) - P.L: r.start + int(u)]
                       for r, u in zip(pool.itertuples(index=False), u_secret)]).astype(np.float32)
    fut_b = np.stack([series_of[r.dataset][r.series][r.start + int(u): r.start + int(u) + P.H]
                      for r, u in zip(pool.itertuples(index=False), u_secret)]).astype(np.float64)
    loc_b, sc_b = C3.loc_scale(past_b.astype(np.float64))
    yn_b = C3.norm(fut_b, loc_b, sc_b)

    rows = []
    for n_epochs in (3, 5, 10):
        bk = FTS.load_backend("c3", "amazon/chronos-3-small", device)
        model = bk["model"]; model.train()
        lv = bk["levels"]; i13 = C3.subset(lv, C3.LV13); lv_eval, idx_eval = lv[i13], i13
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        # Standard realistic fine-tuning: mix 200 benchmark windows (n_epochs passes) into 20x background (5% contamination!)
        pl_p = np.tile(p_cont, (n_epochs, 1))
        pl_f = np.tile(f_cont, (n_epochs, 1))
        order = rng.permutation(len(pl_p))
        bs, n_pl = 64, 4  # only 6.25% contaminated windows per batch!
        steps = int(math.ceil(len(pl_p) / n_pl)) + 30
        for step in range(steps):
            for pg in opt.param_groups:
                pg["lr"] = FTS.cosine_lr(step, steps, 1e-5, warmup=20)
            if step * n_pl < len(order):
                idx = order[step * n_pl: (step + 1) * n_pl]
                bp, bf = P.sample_background(bg_pools, bs - len(idx), rng)
                pb = np.concatenate([pl_p[idx], bp], axis=0)
                fb = np.concatenate([pl_f[idx], bf], axis=0)
            else:
                pb, fb = P.sample_background(bg_pools, bs, rng)
            loss = FTS.train_step(bk, pb, fb, None, device)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        model.eval()
        loss_mat = np.empty((len(pool), K), dtype=np.float64)
        for d in range(K):
            inp = past_b if d == 0 else past_b[:, :-d]
            q = FTS._forecast_q(bk, inp, P.H + d, 128)[:, :, d: d + P.H]
            loss_mat[:, d] = C3.pinball(yn_b, C3.norm(q, loc_b, sc_b)[:, idx_eval], lv_eval).mean(1)
        sc = spectral_comb_scores(loss_mat, period)
        p_acc = float((sc["pred_phase"][is_contam] == u_secret[is_contam]).mean())
        for sname, arr in [
            ("raw_loss_blind", -loss_mat[:, 0]),
            ("blind_spectral_snr", sc["spectral_snr"]),
            ("blind_fold_drop", sc["fold_drop"]),
        ]:
            r = _metrics(arr[is_contam], arr[~is_contam])
            rows.append(dict(
                experiment="real_benchmark_contam", model="chronos-3-small", period=16, dose=n_epochs,
                score=sname, auc=r["auc"], tpr1=r["tpr1"], phase_acc=p_acc, phase_chance=1.0 / 16,
            ))
        print(f"  [Real Contam {n_epochs:2d} epochs @ 6% batch] raw={rows[-3]['auc']:.3f} | "
              f"BLIND_fold={rows[-1]['auc']:.3f} ({100*rows[-1]['tpr1']:4.1f}%) | "
              f"BLIND_fft={rows[-2]['auc']:.3f} | phase_acc={100*p_acc:4.1f}%", flush=True)
        del bk, model, opt; torch.cuda.empty_cache()
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_spectral_audit.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        df, series_of = P.build_benchmark(group_seed=0)
        bg_pools = P.load_background_pools()

        # Prefer health-gated Wave B checkpoints if ready, else ladder exact_s0
        c3_ckpt = Path("outputs/gated_ladder_c3/exact_s0/checkpoint")
        if not (c3_ckpt / "config.json").exists():
            c3_ckpt = Path("outputs/ladder_c3/exact_s0/checkpoint")
        tfm_ckpt = Path("outputs/gated_ladder_timesfm/exact_s0/checkpoint")
        if not (tfm_ckpt / "config.json").exists():
            tfm_ckpt = Path("outputs/ladder_timesfm/exact_s0/checkpoint")

        all_rows = []
        all_rows.extend(eval_phase_blind_model("c3", "chronos-3-small", "amazon/chronos-3-small", c3_ckpt, 16, df, series_of, device))
        all_rows.extend(eval_phase_blind_model("timesfm", "timesfm-2.0", "google/timesfm-2.0-500m-pytorch", tfm_ckpt, 32, df, series_of, device))
        all_rows.extend(run_real_benchmark_contamination(df, series_of, bg_pools, device))

        res = pd.DataFrame(all_rows)
        res.to_csv(OUT_DIR / "spectral_audit_results.csv", index=False)
        (OUT_DIR / "report.txt").write_text(res.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n")
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nSpectral audit finished in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
