"""Wave A — Moirai-1.1-R-base (patch=32) Visual Probes for envs/uni2ts.

Trains one health-gated seed-0 Moirai-1.1-R-base checkpoint (lr=1e-5, verifying <5% drift!),
saves it for reuse, and runs:
  1. Long Periodic Comb (Shift 0 -> 192, single-pass masked encoder!) -> comb_0_192_moirai.csv
  2. Per-series scores for Fig. 4 Histograms & Log-Log ROCs -> hist_roc_moirai.parquet

    envs/uni2ts/.venv/bin/python src/run_visual_probes_moirai.py
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from uni2ts.model.moirai import MoiraiModule

sys.path.insert(0, str(Path(__file__).resolve().parent))
import framing_pool as P
import run_framing_moirai as RM
from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("VISUAL_PROBES_OUT", "outputs/visual_probes"))
COMB_SHIFTS_192 = sorted(set(
    list(range(0, 33, 2)) + [1, 3, 5, 7, 9, 15, 17, 31, 33]
    + list(range(36, 193, 4))
))


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def _balanced_sub(df, n_each=200):
    rng = np.random.default_rng(42)
    m = df[df.dose == 64]; n = df[df.dose == 0]
    if len(m) > n_each:
        m = m.iloc[rng.choice(len(m), n_each, replace=False)]
    if len(n) > n_each:
        n = n.iloc[rng.choice(len(n), n_each, replace=False)]
    return pd.concat([m, n], ignore_index=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    model_name = "Salesforce/moirai-1.1-R-base"
    lr = float(os.environ.get("MOIRAI_LR", "1e-5"))

    t0 = time.time()
    df, series_of = P.build_benchmark(group_seed=0)
    bg_pools = P.load_background_pools()
    sub = _balanced_sub(df, n_each=200)
    is_mem = (sub.dose == 64).to_numpy()

    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start]
                         for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H]
                        for r in sub.itertuples(index=False)]).astype(np.float32)
    past_z, fut_z = RM._zscore_pair(past_all, fut_all)

    base_m = MoiraiModule.from_pretrained(model_name).to(device).float().eval()
    ckpt = OUT_DIR / "moirai_s0_ckpt.pt"
    if ckpt.exists():
        pl_m = MoiraiModule.from_pretrained(model_name).to(device).float()
        pl_m.load_state_dict(torch.load(ckpt, map_location=device))
        pl_m.eval()
        print(f"[Moirai] loaded cached checkpoint {ckpt}", flush=True)
    else:
        print(f"[Moirai] training seed-0 at lr={lr:.1e}...", flush=True)
        pl_m, tmin = RM.train_moirai(model_name, df, series_of, bg_pools, seed=0, lr=lr, device=device, bs=64, cooldown=50)
        torch.save(pl_m.state_dict(), ckpt)
        print(f"[Moirai] saved {ckpt} ({tmin:.1f}m)", flush=True)

    # Check exact drift on dose=0 non-members
    nll_pl0 = RM.moirai_nll_per_step(pl_m, past_z, fut_z, device, bs=128).mean(1)
    nll_bs0 = RM.moirai_nll_per_step(base_m, past_z, fut_z, device, bs=128).mean(1)
    drift_d0 = float(nll_pl0[~is_mem].mean() - nll_bs0[~is_mem].mean())
    print(f"[Moirai] drift_d0 = {drift_d0:+.4f} nats (PPL ratio = {math.exp(drift_d0):.4f})", flush=True)

    comb_rows = []
    for d in COMB_SHIFTS_192:
        if d == 0:
            nll_pl, nll_bs = nll_pl0, nll_bs0
        else:
            inp = past_z[:, :-d]
            ext_fut = np.concatenate([past_z[:, -d:], fut_z], axis=1)
            nll_pl = RM.moirai_nll_per_step(pl_m, inp, ext_fut, device, bs=64)[:, d: d + P.H].mean(1)
            nll_bs = RM.moirai_nll_per_step(base_m, inp, ext_fut, device, bs=64)[:, d: d + P.H].mean(1)
        ref = -(nll_pl - nll_bs)
        sdiff = nll_pl - nll_pl0
        r_ref = _metrics(ref[is_mem], ref[~is_mem])
        r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
        comb_rows.append(dict(
            model="moirai-1.1-R-base", family="patch_32", knob="start_shift", setting=float(d),
            input_change_pct=0.0 if d == 0 else (100.0 * (d // 32) / (P.L // 32) if d % 32 == 0 else 100.0),
            mem_loss_mean=float(np.nanmean(nll_pl[is_mem])),
            mem_loss_sd=float(np.nanstd(nll_pl[is_mem])),
            non_loss_mean=float(np.nanmean(nll_pl[~is_mem])),
            non_loss_sd=float(np.nanstd(nll_pl[~is_mem])),
            ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
            shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            shift_diff_jac_auc=np.nan,
        ))
    pd.DataFrame(comb_rows).to_csv(OUT_DIR / "comb_0_192_moirai.csv", index=False)

    # Save per-series scores for Fig. 4 Histograms & Log-Log ROCs (probe = shift +1)
    inp1 = past_z[:, :-1]; ext1 = np.concatenate([past_z[:, -1:], fut_z], axis=1)
    nll_pl1 = RM.moirai_nll_per_step(pl_m, inp1, ext1, device, bs=64)[:, 1: 1 + P.H].mean(1)
    nll_bs1 = RM.moirai_nll_per_step(base_m, inp1, ext1, device, bs=64)[:, 1: 1 + P.H].mean(1)
    pd.DataFrame(dict(
        dataset=sub.dataset, series=sub.series, is_mem=is_mem,
        raw_loss=-nll_pl0, ref_loss=-(nll_pl0 - nll_bs0),
        minkpp=np.nan,
        framing_probe=nll_pl1 - nll_pl0,
        framing_probe_base=nll_bs1 - nll_bs0,
    )).to_parquet(OUT_DIR / "hist_roc_moirai.parquet", index=False)
    print(f"[Moirai] done in {(time.time() - t0) / 60:.1f}m! d=16 ref={comb_rows[COMB_SHIFTS_192.index(16)]['ref_auc']:.3f}, "
          f"d=32 ref={comb_rows[COMB_SHIFTS_192.index(32)]['ref_auc']:.3f}, d=192 ref={comb_rows[-1]['ref_auc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
