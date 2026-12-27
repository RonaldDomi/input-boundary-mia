"""Wave A Job 2 (Part 2): Moirai-1.1-R-base Released Audit for Section 2 & Section 6 (envs/uni2ts).

Uses strictly model-accurate Moirai-1.1 seen/unseen labels from metadata/model_labels.csv,
deterministic MD5 seeding (eval_utils.stable_seed), exact DeLong CIs, per-pair breakdown,
and RunRecord provenance.

    envs/uni2ts/.venv/bin/python src/run_released_audit_moirai.py
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from uni2ts.model.moirai import MoiraiModule

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_utils as EU
import framing_pool as P
import labels as LB
import run_framing_moirai as RM
from run_record import RunRecord
from ts_data import download, load

OUT_DIR = Path(os.environ.get("RELEASED_AUDIT_OUT", "outputs/released_audit_v2"))

CANDIDATE_UNMATCHED = [
    "m4_hourly", "electricity_hourly", "taxi_30min", "wind_farms_hourly", "kdd_cup_2018",
    "traffic", "london_smart_meters", "uber_tlc_hourly",
    "nn5_daily", "m5", "loop_seattle", "bitbrains_fast_storage", "dominick", "mexico_city_bikes", "solar_1h",
]
ALL_TWIN_PAIRS = [
    ("taxi_30min", "taxi_30min_2026"),
    ("pedestrian_counts", "pedestrian_counts_2026"),
    ("wind_farms_hourly", "wind_farms_hourly_2026"),
    ("mexico_city_bikes", "ecobici_2026"),
    ("uber_tlc_hourly", "uber_tlc_hourly_2026"),
]
NONMEM_GROUP_A = ["nyc_taxi_2026", "ecobici_2026", "taxi_30min_2026"]
NONMEM_GROUP_B = ["era5_2026", "wind_farms_hourly_2026", "energinet_2026"]


def sample_windows(specs, L=512, H=64, max_series=180, seed=0):
    rows = []
    for ds, side, grp in specs:
        S, _ = load(ds)
        rng = np.random.default_rng(EU.stable_seed(ds, seed))
        per = EU.period_for_dataset(ds)
        picked = 0
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float32)
            if len(y) < L + H + 32:
                continue
            hi = int(len(y) * 0.8) - H if side == "M" else len(y) - H
            if hi <= L + 32:
                continue
            s = int(rng.integers(L + 32, hi + 1))
            p, f = y[s - L: s], y[s: s + H]
            if not np.isfinite(f).all() or np.nanstd(f) < 1e-6 or np.isnan(p).mean() > 0.15 or np.nanstd(p) < 1e-6:
                continue
            rows.append(dict(pair=grp, dataset=ds, side=side, series=int(j), orig_len=int(len(y)),
                             past=p.copy(), future=f.copy(), snaive=P.snaive_mae(p, f, period=per)))
            picked += 1
            if picked >= max_series:
                break
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keep_pairs = [grp for grp, g in df.groupby("pair") if (g.side == "M").sum() >= 5 and (g.side == "N").sum() >= 5]
    return df[df.pair.isin(keep_pairs)].reset_index(drop=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    lbl = LB.load_model_labels("moirai-1.1")
    seen_u = [d for d in CANDIDATE_UNMATCHED if lbl.get(d) == "seen"][:5]
    unseen_u = [d for d in CANDIDATE_UNMATCHED if lbl.get(d) == "unseen"][:5]
    twins = [(m, n) for m, n in ALL_TWIN_PAIRS if lbl.get(m) == "seen"]
    cfg = dict(
        script="src/run_released_audit_moirai.py", model="Salesforce/moirai-1.1-R-base",
        out=str(OUT_DIR), unmatched_m=seen_u, unmatched_n=unseen_u, twins=twins,
    )

    with RunRecord(OUT_DIR, cfg) as record:
        unm_specs = [(d, "M", "unmatched") for d in seen_u] + [(d, "N", "unmatched") for d in unseen_u]
        twin_specs = [(m, "M", m) for m, _ in twins] + [(n, "N", m) for m, n in twins]
        neg_specs = [(d, "M", "nonmem_neg") for d in NONMEM_GROUP_A] + [(d, "N", "nonmem_neg") for d in NONMEM_GROUP_B]
        for ds in sorted({d for d, _, _ in unm_specs + twin_specs + neg_specs}):
            record.add_data(ds, download(ds))

        mod = MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base").to(device).float().eval()
        splits = {
            "unmatched": sample_windows(unm_specs, max_series=180, seed=0),
            "twins_matched": sample_windows(twin_specs, max_series=200, seed=0),
            "nonmem_vs_nonmem": sample_windows(neg_specs, max_series=180, seed=0),
        }

        rows, pair_rows, rep = [], [], ["Wave A (Clean Per-Model Labels) — Moirai-1.1-R-base Released Audit\n"]
        for sname, W in splits.items():
            t0 = time.time()
            past_all = np.stack(W.past).astype(np.float32)
            fut_all = np.stack(W.future).astype(np.float32)
            past_z, fut_z = RM._zscore_pair(past_all, fut_all)
            nll0 = RM.moirai_nll_per_step(mod, past_z, fut_z, device, bs=128).mean(1)
            snaive = W.snaive.to_numpy(dtype=np.float64)
            out = {"raw_loss": -nll0, "snaive_cal": -nll0 + np.log(np.maximum(snaive, 1e-6))}
            for d in [1, 16, 32]:
                inp = past_z[:, :-d]
                ext_fut = np.concatenate([past_z[:, -d:], fut_z], axis=1)
                nll_sh = RM.moirai_nll_per_step(mod, inp, ext_fut, device, bs=64)[:, d: d + 64].mean(1)
                out[f"shift_{d}"] = nll_sh - nll0
            out["sawtooth"] = out["shift_16"] - out["shift_32"]
            out["framing_probe"] = out["shift_16"] - out["shift_32"]
            sc = pd.DataFrame(out)
            df = W[["pair", "dataset", "side", "series", "orig_len", "snaive"]].reset_index(drop=True).join(sc)
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), OUT_DIR / f"moirai-1.1-R-base_{sname}.parquet")

            rep.append(f"== moirai-1.1-R-base | {sname} (N={len(W)}, M={(df.side=='M').sum()}, N_nm={(df.side=='N').sum()}, {time.time() - t0:.1f}s)")
            for col in sc.columns:
                m_all = df[df.side == "M"][col].dropna().to_numpy()
                n_all = df[df.side == "N"][col].dropna().to_numpy()
                a_pool, se_pool = EU.delong_auc_se(m_all, n_all)
                ci_lo, ci_hi = float(a_pool - 1.96 * se_pool), float(a_pool + 1.96 * se_pool)
                a_pair = np.nan
                if sname == "twins_matched":
                    per = []
                    for pkey, g in df.groupby("pair"):
                        th_p, se_p = EU.delong_auc_se(g[g.side == "M"][col], g[g.side == "N"][col])
                        if np.isfinite(th_p):
                            per.append(th_p)
                            if col in ("framing_probe", "raw_loss", "snaive_cal"):
                                pair_rows.append(dict(
                                    model="moirai-1.1-R-base", pair=pkey, score=col, auc=th_p, se=se_p,
                                    ci_lo=th_p - 1.96 * se_p, ci_hi=th_p + 1.96 * se_p,
                                    n_m=int((g.side == "M").sum()), n_n=int((g.side == "N").sum()),
                                ))
                    a_pair = float(np.nanmean(per)) if per else np.nan
                thr = float(np.quantile(n_all, 0.99))
                tpr1 = float((m_all > thr).mean())
                rows.append(dict(
                    model="moirai-1.1-R-base", split=sname, score=col,
                    auc=a_pool, auc_pooled=a_pool, se_pooled=se_pool,
                    ci_lo=ci_lo, ci_hi=ci_hi, auc_pair_mean=a_pair,
                    tpr1=tpr1, n_m=len(m_all), n_n=len(n_all),
                ))
                extra = f"  pair_mean={a_pair:.3f}" if np.isfinite(a_pair) else ""
                rep.append(f"  {col:16s}  pooled={a_pool:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]{extra}  TPR@1%={100*tpr1:4.1f}%")
            rep.append("")

        pd.DataFrame(rows).to_csv(OUT_DIR / "summary_moirai.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(OUT_DIR / "per_pair_twins_moirai.csv", index=False)
        (OUT_DIR / "report_moirai.txt").write_text("\n".join(rep) + "\n")
        print("\n".join(rep), flush=True)


if __name__ == "__main__":
    main()
