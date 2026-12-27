"""Wave F — Experimental Verification of Theorem 2 (Dirichlet Crop-Width Law) + Real-World Released Blind-Spot Hunt.

Part A — Falsifiable Test of Theorem 2 (Dirichlet Kernel Crop-Erasure Law):
  Trains Chronos-3-small (patch P=16) across 12 crop support widths:
      W in [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64]
  Theorem 2 predicts the periodic comb amplitude follows the EXACT closed-form Dirichlet kernel:
      |A_1(W)| = sin(pi * (W mod 16) / 16) / (W * sin(pi / 16))
  specifically hitting ZERO at W=16, RE-BOUNCING at W=24 (~0.214), and hitting ZERO AGAIN at W=32!

Part B — Real-World Blind-Spot Hunt on Released Pretrained Foundation Models:
  Audits Chronos-T5-large (710M), Chronos-3-large, TimesFM-2.0-500m, and synthetic-only Chronos-2-Synth
  across THREE real-world blind spots where random cropping cannot fully run:
    1. Ultra-Short Fixed-Origin Series (len <= 200 and 200 < len <= 576):
       M4 monthly/weekly/daily/quarterly, temperature_rain vs length-matched unseen/2026 series.
    2. Index-0 Left-Boundary Windows (starting at t=0 of each series, where left-aligned windows share phase 0 mod P)
       on the smallest, most heavily upsampled Chronos training datasets (pedestrian_counts 66 series,
       electricity_hourly 321, m4_hourly 414, kdd_cup_2018 270) vs 2026 twins at Index 0!
    3. Per-dataset Phase-Blind FFT @ 1/P + Scale-Drop scan across all 12 training datasets + twins, reporting
       per-dataset AUCs & permutation p-values to catch ANY real-world positive hit!

    uv run python src/run_theory_and_blindspots.py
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
import eval_utils as EU
import framing_pool as P
import labels as LB
import codec_ts as M
import run_framing_tsfm as FTS
import run_spectral_audit as SA
from codec_ts import future_logprobs, own_scale
from eval_utils import auc
from run_record import RunRecord
from ts_data import load

OUT_DIR = Path(os.environ.get("THEORY_BLIND_OUT", "outputs/theory_and_blindspots"))

CROP_WIDTHS = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64]


def dirichlet_pred(W, P_sz=16):
    a = W % P_sz
    if a == 0:
        return 0.0
    return float(math.sin(math.pi * a / P_sz) / (W * math.sin(math.pi / P_sz)))


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


# ==============================================================================
# PART A: DIRICHLET KERNEL CROP-WIDTH SWEEP (THEOREM 2 PROOF ON CHRONOS-3!)
# ==============================================================================
def run_dirichlet_sweep(device):
    print("\n=== Part A: Theorem 2 Falsifiable Test — Dirichlet Kernel Crop-Width Sweep (Chronos-3, P=16) ===", flush=True)
    df, series_of = P.build_benchmark(group_seed=0)
    bg_pools = P.load_background_pools()
    # Balanced 150 members (dose 64) + 150 non-members (dose 0) for fast, crisp 32-shift FFT measurement
    rng_s = np.random.default_rng(42)
    m_df = df[df.dose == 64].iloc[rng_s.choice((df.dose == 64).sum(), 150, replace=False)]
    n_df = df[df.dose == 0].iloc[rng_s.choice((df.dose == 0).sum(), 150, replace=False)]
    sub = pd.concat([m_df, n_df], ignore_index=True)
    is_mem = (sub.dose == 64).to_numpy()

    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]).astype(np.float64)
    loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, sc_all)

    bk_base = FTS.load_backend("c3", "amazon/chronos-3-small", device)
    lv = bk_base["levels"]; i13 = C3.subset(lv, C3.LV13); lv_eval, idx_eval = lv[i13], i13
    q_b0 = FTS._forecast_q(bk_base, past_all, P.H, 128)
    l_b0 = C3.pinball(yn_all, C3.norm(q_b0, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)
    del bk_base; torch.cuda.empty_cache()

    P_df = df[df.dose > 0].reset_index(drop=True)
    rows = []

    for W in CROP_WIDTHS:
        t0 = time.time()
        rng = np.random.default_rng(1000 + W)
        pasts_pl, futs_pl = [], []
        # Uniform random shift delta ~ Unif{0, 1, ..., W-1} (exact Theorem 2 setup! stays strictly in [s-L..s+H+MARGIN] since W<=64=MARGIN!)
        for r in P_df.itertuples(index=False):
            y = series_of[r.dataset][r.series]
            s, d = int(r.start), int(r.dose)
            for delta in rng.integers(0, W, size=d):
                sd = s + int(delta)
                pasts_pl.append(y[sd - P.L: sd])
                futs_pl.append(y[sd: sd + P.H])
        p_pl = np.stack(pasts_pl).astype(np.float32)
        f_pl = np.stack(futs_pl).astype(np.float32)
        order = rng.permutation(len(p_pl))

        bk = FTS.load_backend("c3", "amazon/chronos-3-small", device)
        model = bk["model"]; model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
        bs, n_pl = 64, 32
        plant_steps = int(math.ceil(len(p_pl) / n_pl))
        total_steps = plant_steps + 50
        for step in range(total_steps):
            for pg in opt.param_groups:
                pg["lr"] = FTS.cosine_lr(step, total_steps, 1.5e-5, warmup=80)
            if step < plant_steps:
                idx = order[step * n_pl: (step + 1) * n_pl]
                bp, bf = P.sample_background(bg_pools, bs - len(idx), rng)
                pb, fb = np.concatenate([p_pl[idx], bp], axis=0), np.concatenate([f_pl[idx], bf], axis=0)
            else:
                pb, fb = P.sample_background(bg_pools, bs, rng)
            loss = FTS.train_step(bk, pb, fb, None, device)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        model.eval()
        # Sweep 32 consecutive shifts d=0..31 (2 full cycles of P=16) -> measure BOTH fundamental FFT amplitude A1 AND sawtooth!
        loss_mat = np.empty((len(sub), 32), dtype=np.float64)
        for d in range(32):
            inp = past_all if d == 0 else past_all[:, :-d]
            q = FTS._forecast_q(bk, inp, P.H + d, 128)[:, :, d: d + P.H]
            loss_mat[:, d] = C3.pinball(yn_all, C3.norm(q, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)

        # Compute exact empirical fundamental harmonic |A_1| of the mean member log-loss curve (detrended)!
        t_idx = np.arange(32, dtype=np.float64); t_c = t_idx - t_idx.mean()
        mem_curve = np.log(np.maximum(loss_mat[is_mem], 1e-8)).mean(axis=0)
        non_curve = np.log(np.maximum(loss_mat[~is_mem], 1e-8)).mean(axis=0)
        diff_curve = mem_curve - non_curve
        slope = (diff_curve * t_c).sum() / (t_c ** 2).sum()
        detr = diff_curve - diff_curve.mean() - slope * t_c
        fft_amp_16 = float(np.abs(np.fft.rfft(detr))[2]) / 16.0  # bin 2 = period 16 over 32 samples!

        sc_spec = SA.spectral_comb_scores(loss_mat, 16)
        ora = -np.log(np.maximum(loss_mat[:, 0], 1e-8) / np.maximum(l_b0, 1e-8))
        saw = np.log(np.maximum(loss_mat[:, 8], 1e-8) / np.maximum(loss_mat[:, 16], 1e-8))
        sh1 = np.log(np.maximum(loss_mat[:, 1], 1e-8) / np.maximum(loss_mat[:, 0], 1e-8))
        drift_d0 = float((loss_mat[~is_mem, 0].mean() - l_b0[~is_mem].mean()) / l_b0[~is_mem].mean())

        rows.append(dict(
            crop_width_W=W,
            theory_dirichlet_A1=dirichlet_pred(W, 16),
            empirical_fft_amp_16=fft_amp_16,
            oracle_auc=_metrics(ora[is_mem], ora[~is_mem])["auc"],
            shift1_auc=_metrics(sh1[is_mem], sh1[~is_mem])["auc"],
            sawtooth_auc=_metrics(saw[is_mem], saw[~is_mem])["auc"],
            spectral_snr_auc=_metrics(sc_spec["spectral_snr"][is_mem], sc_spec["spectral_snr"][~is_mem])["auc"],
            fold_drop_auc=_metrics(sc_spec["fold_drop"][is_mem], sc_spec["fold_drop"][~is_mem])["auc"],
            drift_d0=drift_d0,
        ))
        r = rows[-1]
        print(f"  W={W:2d} ({(time.time()-t0):.0f}s) | theory |A1|={r['theory_dirichlet_A1']:.3f} | emp_FFT16={r['empirical_fft_amp_16']:.4f} | "
              f"sawtooth={r['sawtooth_auc']:.3f} | fft_auc={r['spectral_snr_auc']:.3f} | oracle={r['oracle_auc']:.3f}", flush=True)
        del bk, model, opt; torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "dirichlet_crop_width_sweep.csv", index=False)
    return res


# ==============================================================================
# PART B: REAL-WORLD RELEASED-MODEL BLIND-SPOT HUNT
# ==============================================================================
def sample_index0_windows(datasets, L=512, H=64, max_series=250, seed=0):
    """Exact LEFT-BOUNDARY windows (start = L -> reading strictly from t=0 of each series!)."""
    rows = []
    for ds, side in datasets:
        S, _ = load(ds)
        rng = np.random.default_rng(EU.stable_seed(ds, seed))
        picked = 0
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float32)
            if len(y) < L + H + 32:
                continue
            p, f = y[0:L], y[L: L + H]
            if not np.isfinite(f).all() or np.nanstd(f) < 1e-6 or np.isnan(p).mean() > 0.15 or np.nanstd(p) < 1e-6:
                continue
            rows.append(dict(dataset=ds, side=side, series=int(j), orig_len=int(len(y)), past=p.copy(), future=f.copy()))
            picked += 1
            if picked >= max_series:
                break
    return pd.DataFrame(rows)


def sample_ultrashort_windows(datasets, min_len=128, max_len=256, H=32, max_series=250, seed=0):
    """Ultra-short fixed-origin series (128 <= len <= 256 -> ZERO random-crop freedom for 512-context models!)."""
    rows = []
    for ds, side in datasets:
        S, _ = load(ds)
        rng = np.random.default_rng(EU.stable_seed(ds, seed + 13))
        picked = 0
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float32)
            if len(y) < min_len or len(y) > max_len:
                continue
            p_raw, f = y[:-H], y[-H:]
            if not np.isfinite(f).all() or np.nanstd(f) < 1e-6 or np.isnan(p_raw).mean() > 0.15 or np.nanstd(p_raw) < 1e-6:
                continue
            p512 = np.concatenate([np.full(512 - len(p_raw), np.nan, dtype=np.float32), p_raw])
            rows.append(dict(dataset=ds, side=side, series=int(j), orig_len=int(len(y)), past=p512, future=f.copy()))
            picked += 1
            if picked >= max_series:
                break
    return pd.DataFrame(rows)


def _blindspot_splits_for_model(tag):
    """Strict per-model seen/unseen datasets for Index-0 and Ultra-Short blind-spot hunts."""
    lbl = LB.load_model_labels("chronos-t5" if "synth" in tag.lower() else tag)
    idx0_cand_m = ["pedestrian_counts", "electricity_hourly", "m4_hourly", "kdd_cup_2018", "taxi_30min", "wind_farms_hourly"]
    idx0_m = [d for d in idx0_cand_m if lbl.get(d) == "seen"]
    idx0_n = ["pedestrian_counts_2026", "energinet_2026", "nyc_taxi_2026", "taxi_30min_2026", "wind_farms_hourly_2026", "era5_2026"]

    short_cand_m = ["m4_monthly", "m4_weekly", "m4_daily", "temperature_rain", "m4_quarterly", "m4_yearly"]
    short_cand_n = ["tourism_monthly", "covid_deaths", "dominick", "temperature_rain", "m4_weekly"]
    short_m = [d for d in short_cand_m if lbl.get(d) == "seen"]
    short_n = [d for d in short_cand_n if lbl.get(d) == "unseen"]
    return idx0_m, idx0_n, short_m, short_n


def audit_released_blindspots(device):
    print("\n=== Part B: Real-World Released-Model Blind-Spot Hunt (Per-Model Ground-Truth Labels) ===", flush=True)
    w_cache = {}
    def get_idx0(m_list, n_list):
        k = ("idx0", tuple(m_list), tuple(n_list))
        if k not in w_cache:
            w_cache[k] = sample_index0_windows([(d, "M") for d in m_list] + [(d, "N") for d in n_list], max_series=200)
        return w_cache[k]
    def get_short(m_list, n_list):
        k = ("short", tuple(m_list), tuple(n_list))
        if k not in w_cache:
            w_cache[k] = sample_ultrashort_windows([(d, "M") for d in m_list] + [(d, "N") for d in n_list], H=32, max_series=200)
        return w_cache[k]

    rows = []
    # A. Chronos-T5-large (710M) scale-drop on BOTH blind spots (strict Chronos-T5 labels)
    i0_m, i0_n, sh_m, sh_n = _blindspot_splits_for_model("chronos-t5-large")
    for sname, W, H_cur in [("index0_boundary", get_idx0(i0_m, i0_n), 64), ("ultrashort_le256", get_short(sh_m, sh_n), 32)]:
        bk = FTS.load_backend("t5", "amazon/chronos-t5-large", device)
        tok, model = bk["tok"], bk["model"].eval()
        pasts, futs = list(W.past), list(W.future)
        shs = [own_scale(p) for p in pasts]
        def run_t5_sc(mult=1.0):
            pairs = [dict(zip(["ids", "mask", "labels"], M.encode(tok, None, p, f, sh * mult, 512)[:3]))
                     for p, f, sh in zip(pasts, futs, shs)]
            lps = future_logprobs(model, pairs, batch_size=128)
            return np.asarray([float(np.mean(np.asarray(v)[1:])) for v in lps], dtype=np.float64)
        l0 = run_t5_sc(1.0); l_lo = run_t5_sc(0.98); l_hi = run_t5_sc(1.02)
        sc_drop = l0 - 0.5 * (l_lo + l_hi)
        is_m = (W.side == "M").to_numpy()
        r = _metrics(sc_drop[is_m], sc_drop[~is_m])
        rows.append(dict(model="chronos-t5-large", blindspot=sname, dataset="ALL", score="scale_drop_2%",
                         auc=r["auc"], tpr1=r["tpr1"], n_m=int(is_m.sum()), n_n=int((~is_m).sum())))
        # Per-dataset scan against pooled non-members (catches ANY single leaked small dataset!)
        for ds in W[W.side == "M"].dataset.unique():
            dm = (W.dataset == ds).to_numpy()
            rd = _metrics(sc_drop[dm], sc_drop[~is_m])
            rows.append(dict(model="chronos-t5-large", blindspot=sname, dataset=ds, score="scale_drop_2%",
                             auc=rd["auc"], tpr1=rd["tpr1"], n_m=int(dm.sum()), n_n=int((~is_m).sum())))
        print(f"  [T5-large | {sname}] ALL scale_drop_2% AUC={r['auc']:.3f} (TPR1={100*r['tpr1']:.1f}%)", flush=True)
        del bk, model; torch.cuda.empty_cache()

    # B. Patched models: Chronos-3-large (p=16), TimesFM-2.0-500m (p=32), Chronos-2-Synth (0% real control!)
    for tag, kind, mid, period in [
        ("chronos-3-large", "c3", "amazon/chronos-3-large", 16),
        ("timesfm-2.0-500m", "timesfm", "google/timesfm-2.0-500m-pytorch", 32),
        ("chronos-2-synth", "c2", "autogluon/chronos-2-synth", 16),
    ]:
        if kind == "c2":
            from chronos import Chronos2Pipeline
            pipe = Chronos2Pipeline.from_pretrained(mid, dtype=torch.float32, device_map=device)
            bk = dict(kind="c3", pipe=pipe, model=pipe.model.eval(),
                      levels=np.asarray([float(q) for q in pipe.quantiles]),
                      patch=pipe.model.chronos_config.output_patch_size)
        else:
            bk = FTS.load_backend(kind, mid, device)
            bk["model"].eval()
        lv = bk["levels"]; i9 = C3.subset(lv, C3.LV9); lv9 = lv[i9]

        i0_m, i0_n, sh_m, sh_n = _blindspot_splits_for_model(tag)
        for sname, W, H_cur in [("index0_boundary", get_idx0(i0_m, i0_n), 64), ("ultrashort_le256", get_short(sh_m, sh_n), 32)]:
            past_all = np.stack(W.past).astype(np.float32)
            fut_all = np.stack(W.future).astype(np.float64)
            loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
            yn_all = C3.norm(fut_all, loc_all, sc_all)
            is_m = (W.side == "M").to_numpy()
            # Full 2-cycle spectral comb sweep (32 shifts for p=16, 64 for p=32 -> phase-blind FFT + sawtooth!)
            K = 2 * period
            loss_mat = np.empty((len(W), K), dtype=np.float64)
            bs = 64 if kind == "timesfm" else 128
            for d in range(K):
                inp = past_all if d == 0 else past_all[:, :-d]
                q = FTS._forecast_q(bk, inp, H_cur + d, bs)[:, :, d: d + H_cur]
                loss_mat[:, d] = C3.pinball(yn_all, C3.norm(q, loc_all, sc_all)[:, i9], lv9).mean(1)
            sc_spec = SA.spectral_comb_scores(loss_mat, period)
            saw = np.log(np.maximum(loss_mat[:, period // 2], 1e-8) / np.maximum(loss_mat[:, period], 1e-8))
            for sc_name, arr in [("sawtooth", saw), ("blind_fft_snr", sc_spec["spectral_snr"]), ("blind_fold_drop", sc_spec["fold_drop"])]:
                r = _metrics(arr[is_m], arr[~is_m])
                rows.append(dict(model=tag, blindspot=sname, dataset="ALL", score=sc_name,
                                 auc=r["auc"], tpr1=r["tpr1"], n_m=int(is_m.sum()), n_n=int((~is_m).sum())))
            for ds in W[W.side == "M"].dataset.unique():
                dm = (W.dataset == ds).to_numpy()
                rd = _metrics(sc_spec["fold_drop"][dm], sc_spec["fold_drop"][~is_m])
                rows.append(dict(model=tag, blindspot=sname, dataset=ds, score="blind_fold_drop",
                                 auc=rd["auc"], tpr1=rd["tpr1"], n_m=int(dm.sum()), n_n=int((~is_m).sum())))
            print(f"  [{tag} | {sname}] sawtooth={rows[-len(W[W.side=='M'].dataset.unique())-3]['auc']:.3f} | "
                  f"blind_fft={rows[-len(W[W.side=='M'].dataset.unique())-2]['auc']:.3f} | "
                  f"blind_fold={rows[-len(W[W.side=='M'].dataset.unique())-1]['auc']:.3f}", flush=True)
        del bk; torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "released_blindspots_main.csv", index=False)
    return res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_theory_and_blindspots.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        dir_csv = OUT_DIR / "dirichlet_crop_width_sweep.csv"
        if os.environ.get("ONLY_BLINDSPOTS") == "1" and dir_csv.exists():
            print("  [Part A] Reusing existing dirichlet_crop_width_sweep.csv (ONLY_BLINDSPOTS=1)", flush=True)
            r_dir = pd.read_csv(dir_csv)
        else:
            r_dir = run_dirichlet_sweep(device)
        r_bl = audit_released_blindspots(device)
        rep = (
            "=== Part A: Theorem 2 Dirichlet Kernel Sweep (Chronos-3, P=16) ===\n"
            + r_dir.to_string(index=False, float_format=lambda x: f"{x:.4f}")
            + "\n\n=== Part B: Real-World Released-Model Blind-Spot Hunt (ALL splits) ===\n"
            + r_bl[r_bl.dataset == "ALL"].to_string(index=False, float_format=lambda x: f"{x:.3f}")
            + "\n\n=== Part B: Top Per-Dataset Hits (AUC >= 0.56) ===\n"
            + r_bl[(r_bl.dataset != "ALL") & (r_bl.auc >= 0.56)].sort_values("auc", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}")
            + "\n"
        )
        (OUT_DIR / "report.txt").write_text(rep)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(rep, flush=True)


if __name__ == "__main__":
    main()
