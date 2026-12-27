"""Wave E3 (Part 2): Ultra-High-Resolution Moirai-1.1 193-step integer comb (0..192) in envs/uni2ts.

    envs/uni2ts/.venv/bin/python src/run_highres_curves_moirai.py
"""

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

OUT_DIR = Path(os.environ.get("HIGHRES_OUT", "outputs/highres_curves"))
EVERY_1_TO_192 = list(range(0, 193, 1))


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    model_name = "Salesforce/moirai-1.1-R-base"

    cfg = dict(script="src/run_highres_curves_moirai.py", model=model_name, out=str(OUT_DIR))
    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        df, series_of = P.build_benchmark(group_seed=0)
        rng = np.random.default_rng(42)
        m_df = df[df.dose == 64].iloc[rng.choice((df.dose == 64).sum(), 150, replace=False)]
        n_df = df[df.dose == 0].iloc[rng.choice((df.dose == 0).sum(), 150, replace=False)]
        sub = pd.concat([m_df, n_df], ignore_index=True)
        is_mem = (sub.dose == 64).to_numpy()

        past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]).astype(np.float32)
        fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]).astype(np.float32)
        past_z, fut_z = RM._zscore_pair(past_all, fut_all)

        base_m = MoiraiModule.from_pretrained(model_name).to(device).float().eval()
        ckpt = Path("outputs/visual_probes/moirai_s0_ckpt.pt")
        pl_m = MoiraiModule.from_pretrained(model_name).to(device).float()
        if ckpt.exists():
            pl_m.load_state_dict(torch.load(ckpt, map_location=device))
        else:
            bg_pools = P.load_background_pools()
            pl_m, _ = RM.train_moirai(model_name, df, series_of, bg_pools, seed=0, lr=5e-6, device=device, bs=64, cooldown=50)
        pl_m.eval()

        nll_pl0 = RM.moirai_nll_per_step(pl_m, past_z, fut_z, device, bs=128).mean(1)
        nll_bs0 = RM.moirai_nll_per_step(base_m, past_z, fut_z, device, bs=128).mean(1)

        rows = []
        for d in EVERY_1_TO_192:
            if d == 0:
                nll_pl, nll_bs = nll_pl0, nll_bs0
            else:
                inp = past_z[:, :-d]
                ext_fut = np.concatenate([past_z[:, -d:], fut_z], axis=1)
                nll_pl = RM.moirai_nll_per_step(pl_m, inp, ext_fut, device, bs=64)[:, d: d + P.H].mean(1)
                nll_bs = RM.moirai_nll_per_step(base_m, inp, ext_fut, device, bs=64)[:, d: d + P.H].mean(1)
            ref = -(nll_pl - nll_bs)
            sd = nll_pl - nll_pl0
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_sd = _metrics(sd[is_mem], sd[~is_mem])
            rows.append(dict(model="moirai-1.1-R-base", knob="start_shift", setting=float(d),
                             ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                             shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"]))
        pd.DataFrame(rows).to_csv(OUT_DIR / "highres_comb_0_192_moirai.csv", index=False)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"[Moirai HighRes] 193-step integer comb finished in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
