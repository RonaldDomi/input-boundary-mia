"""Wave E1 (Part 2): Moirai-1.1 3-Size Scaling Law (small 14M, base 91M, large 311M) in envs/uni2ts.

    envs/uni2ts/.venv/bin/python src/run_scaling_laws_moirai.py
"""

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

OUT_DIR = Path(os.environ.get("SCALING_LAWS_OUT", "outputs/scaling_laws"))

MOIRAI_SPECS = [
    dict(tag="moirai-1.1-R-small", model="Salesforce/moirai-1.1-R-small", lr_grid=[2e-5, 1e-5, 5e-6, 2e-6], bs=64, eff_bs=64),
    dict(tag="moirai-1.1-R-base",  model="Salesforce/moirai-1.1-R-base",  lr_grid=[1e-5, 5e-6, 2e-6, 1e-6], bs=64, eff_bs=64),
    dict(tag="moirai-1.1-R-large", model="Salesforce/moirai-1.1-R-large", lr_grid=[5e-6, 2e-6, 1e-6, 5e-7, 2e-7], bs=32, eff_bs=64),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_scaling_laws_moirai.py", out=str(OUT_DIR), specs=MOIRAI_SPECS, seeds=[0, 1])

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        bg_pools = P.load_background_pools()
        seeds = [0, 1]
        parts = []

        for spec in MOIRAI_SPECS:
            tag, mid = spec["tag"], spec["model"]
            sub_out = OUT_DIR / tag
            sub_out.mkdir(parents=True, exist_ok=True)
            done_p = sub_out / "summary_all.csv"
            if done_p.exists():
                parts.append(pd.read_csv(done_p)); continue

            print(f"\n=== [Scaling Moirai] {tag} (bs={spec['bs']}, eff_bs={spec['eff_bs']}) ===", flush=True)
            df0, ser0 = P.build_benchmark(group_seed=0)
            ev0 = df0[df0.dose != -1].reset_index(drop=True)
            base_m0 = MoiraiModule.from_pretrained(mid).to(device).float().eval()
            params_m = round(sum(p.numel() for p in base_m0.parameters()) / 1e6, 2)
            b_sc0 = RM.score_moirai(base_m0, ev0, ser0, device, bs=128)
            del base_m0; torch.cuda.empty_cache()

            chosen_lr = None
            for cand_lr in sorted(spec["lr_grid"], reverse=True):
                pl_m0, _ = RM.train_moirai(
                    mid, df0, ser0, bg_pools, seed=0, lr=cand_lr, device=device,
                    bs=spec["bs"], eff_bs=spec["eff_bs"], cooldown=50,
                )
                p_sc0 = RM.score_moirai(pl_m0, ev0, ser0, device, bs=128)
                del pl_m0; torch.cuda.empty_cache()
                d0 = ev0.dose == 0; lo = ev0.dose == -2
                r_d0 = math.exp(float(p_sc0.loc[d0, "nll0"].mean() - b_sc0.loc[d0, "nll0"].mean()))
                r_lo = math.exp(float(p_sc0.loc[lo, "nll0"].mean() - b_sc0.loc[lo, "nll0"].mean())) if lo.any() else 1.0
                passed = (r_d0 <= 1.05) and (r_lo <= 1.05)
                print(f"  [gate {tag}] lr={cand_lr:.1e} -> ppl_d0={r_d0:.4f}, ppl_lo={r_lo:.4f} (pass={passed})", flush=True)
                if passed:
                    chosen_lr = cand_lr; break
            if chosen_lr is None:
                chosen_lr = min(spec["lr_grid"])

            all_s = []
            for seed in seeds:
                df, ser = (df0, ser0) if seed == 0 else P.build_benchmark(group_seed=seed)
                ev = ev0 if seed == 0 else df[df.dose != -1].reset_index(drop=True)
                if seed == 0:
                    b_sc = b_sc0
                else:
                    bm = MoiraiModule.from_pretrained(mid).to(device).float().eval()
                    b_sc = RM.score_moirai(bm, ev, ser, device, bs=128)
                    del bm; torch.cuda.empty_cache()
                pl_m, _ = RM.train_moirai(
                    mid, df, ser, bg_pools, seed=seed, lr=chosen_lr, device=device,
                    bs=spec["bs"], eff_bs=spec["eff_bs"], cooldown=50,
                )
                p_sc = RM.score_moirai(pl_m, ev, ser, device, bs=128)
                del pl_m; torch.cuda.empty_cache()

                M_df = ev[["dataset", "series", "unit", "dose"]].reset_index(drop=True).copy()
                scores = {
                    "trace_nll_ref": -(p_sc["nll0"] - b_sc["nll0"]),
                    "raw_nll": -p_sc["nll0"],
                    "shift_1": p_sc["shift_1_diff"],
                    "shift_16": p_sc["shift_16_diff"],
                    "shift_32": p_sc["shift_32_diff"],
                    "sawtooth_16_vs_32": p_sc["shift_16_diff"] - p_sc["shift_32_diff"],
                }
                for k, v in scores.items():
                    M_df[k] = np.asarray(v, dtype=np.float64)
                d0 = M_df.dose == 0
                drift_d0 = float(p_sc.loc[d0, "nll0"].mean() - b_sc.loc[d0, "nll0"].mean())
                ev_only = M_df[M_df.dose >= 0]
                rows = []
                for sname in scores:
                    for dose_k in [1, 4, 16, 64]:
                        per = [auc(g[g.dose == dose_k][sname].dropna(), g[g.dose == 0][sname].dropna())
                               for _, g in ev_only.groupby("dataset")
                               if (g.dose == dose_k).sum() >= 2 and (g.dose == 0).sum() >= 5]
                        m_all = ev_only[ev_only.dose == dose_k][sname].dropna().to_numpy()
                        n_all = ev_only[ev_only.dose == 0][sname].dropna().to_numpy()
                        thr = np.quantile(n_all, 0.99)
                        rows.append(dict(kind="moirai", model=tag, params_m=params_m, seed=seed, lr=chosen_lr,
                                         score=sname, dose=dose_k, auc_mean=float(np.mean(per)),
                                         tpr1=float((m_all > thr).mean()), drift_d0=drift_d0))
                all_s.append(pd.DataFrame(rows))
            full = pd.concat(all_s, ignore_index=True)
            full.to_csv(done_p, index=False)
            parts.append(full)

        all_m = pd.concat(parts, ignore_index=True)
        all_m.to_csv(OUT_DIR / "scaling_moirai_all.csv", index=False)
        agg = all_m.groupby(["kind", "model", "params_m", "score", "dose"]).agg(
            auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
            tpr1_mean=("tpr1", "mean"), drift_d0=("drift_d0", "mean"),
        ).reset_index()
        agg.to_csv(OUT_DIR / "scaling_moirai_agg.csv", index=False)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(agg[agg.dose == 64].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)


if __name__ == "__main__":
    main()
