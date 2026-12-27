"""Analyze outputs/framing_check (src/measure_framing_check.py):
  1. Chronos-T5 ultra-fine scale resonance curve (alone_hscale around 1.0)
  2. Chronos-T5 reference-free scale-shift & black-box left-trim attacks (oracle mode)
  3. Chronos-3 split-shift (off-phase 1,2,4,8 vs patch-aligned 16) & left-trim probes
  4. Chronos-3 clean (dose-0-only) group-attention CoDeC (fixing the side-leakage bug)

Reports series-level AUCs (stratified into independent series vs synchronized panels) + TPR@1%FPR.

    uv run python src/framing_check_analysis.py [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PANELS = {"loop_seattle", "pems08", "traffic", "m_dense", "sz_taxi"}


def series_auc(df, col, unit_col, dose_k, min_units=5):
    """Mean per-dataset series-level AUC (dose_k vs dose 0) and pooled TPR@1%FPR."""
    U = df.groupby(["dataset", unit_col, "dose"], as_index=False)[col].mean()
    per_all, per_ind, per_pan = [], [], []
    for ds, g in U.groupby("dataset"):
        m = g[g.dose == dose_k][col].dropna().to_numpy()
        n = g[g.dose == 0][col].dropna().to_numpy()
        if len(m) < min_units or len(n) < min_units:
            continue
        a = auc(m, n)
        per_all.append(a)
        (per_pan if ds in PANELS else per_ind).append(a)
    m_all = U[U.dose == dose_k][col].dropna().to_numpy()
    n_all = U[U.dose == 0][col].dropna().to_numpy()
    thr = np.quantile(n_all, 0.99) if len(n_all) else np.nan
    tpr1 = float((m_all > thr).mean()) if len(m_all) and np.isfinite(thr) else np.nan
    return (np.mean(per_all) if per_all else np.nan,
            np.mean(per_ind) if per_ind else np.nan,
            np.mean(per_pan) if per_pan else np.nan,
            tpr1, len(per_all))


def main(out_dir="outputs/framing_check"):
    out = ROOT / out_dir
    rep = [f"Framing-lock check analysis ({out_dir}); series-level AUC (0.50 = chance) & pooled TPR@1%FPR", ""]

    # ---- 1. T5 alone ultra-fine scale resonance
    df = pq.read_table(out / "t5_alone_scale.parquet").to_pandas()
    piv = df.pivot(index=["dataset", "pool_index", "target", "dose", "mult"], columns="model", values="lp").reset_index()
    piv["ref"] = piv["planted"] - piv["base"]
    rep.append("== 1. Chronos-T5 alone scale resonance (planted - base AUC at dose 64 & 16 vs multiplier around s_hist)")
    rep.append(f"  {'mult':>8s}  {'pct':>8s}  {'d64_all':>8s}  {'d64_ind':>8s}  {'d64_pan':>8s}  {'d16_all':>8s}  {'d64_raw':>8s}")
    for m, g in piv.groupby("mult"):
        a64, i64, p64, _, _ = series_auc(g, "ref", "pool_index", 64)
        a16, _, _, _, _ = series_auc(g, "ref", "pool_index", 16)
        r64, _, _, _, _ = series_auc(g, "planted", "pool_index", 64)
        rep.append(f"  {m:8.4f}  {(m - 1) * 100:+7.2f}%  {a64:8.3f}  {i64:8.3f}  {p64:8.3f}  {a16:8.3f}  {r64:8.3f}")
    rep.append("")

    # ---- 2. T5 oracle scale-shift & black-box left-trim attacks (reference-free!)
    df2 = pq.read_table(out / "t5_oracle_shift.parquet").to_pandas()
    rep.append("== 2. Chronos-T5 reference-free framing-shift attacks (with own 512-past; planted ALONE vs base control)")
    for model_tag in ["base", "planted"]:
        sub = df2[df2.model == model_tag]
        sc = sub[sub.kind == "scale"].pivot(index=["dataset", "pool_index", "target", "dose"], columns="val", values="lp")
        tr = sub[sub.kind == "trim"].pivot(index=["dataset", "pool_index", "target", "dose"], columns="val", values="lp")
        T = sc[[1.0]].rename(columns={1.0: "oracle_raw"}).copy()
        for eps, lo, hi in [("0.5%", 0.995, 1.005), ("1%", 0.99, 1.01), ("2%", 0.98, 1.02), ("5%", 0.95, 1.05)]:
            T[f"scale_drop_{eps}"] = sc[1.0] - 0.5 * (sc[lo] + sc[hi])
        for k in [1.0, 4.0, 16.0, 32.0]:
            T[f"trim_drop_{int(k)}"] = sc[1.0] - tr[k]
        T = T.reset_index()
        rep.append(f"  -- model: {model_tag}")
        rep.append(f"  {'score':>16s}  {'d1':>6s}  {'d4':>6s}  {'d16':>6s}  {'d64_all':>7s}  {'d64_ind':>7s}  {'d64_pan':>7s}  {'d64_tpr1':>8s}")
        for col in [c for c in T.columns if c not in ("dataset", "pool_index", "target", "dose")]:
            a1 = series_auc(T, col, "pool_index", 1)[0]
            a4 = series_auc(T, col, "pool_index", 4)[0]
            a16 = series_auc(T, col, "pool_index", 16)[0]
            a64, i64, p64, tpr1, _ = series_auc(T, col, "pool_index", 64)
            rep.append(f"  {col:>16s}  {a1:6.3f}  {a4:6.3f}  {a16:6.3f}  {a64:7.3f}  {i64:7.3f}  {p64:7.3f}  {tpr1:8.3f}")
    rep.append("")

    # ---- 3. Chronos-3 split_shift & left_trim
    df3 = pq.read_table(out / "c3_framing.parquet").to_pandas()
    rep.append("== 3. Chronos-3-mini framing-shift probes (series-level AUC; higher = more member; log-ratio = log(shifted/orig))")
    # Also compute exact counterfactual log-ratio trace (planted / base at d=0)
    b0 = df3[(df3.model == "c3-mini-base") & (df3.kind == "split_shift") & (df3.val == 0)].set_index("wid")
    p0 = df3[(df3.model == "c3-mini-planted") & (df3.kind == "split_shift") & (df3.val == 0)].set_index("wid")
    tr_df = p0[["dataset", "unit", "dose"]].copy()
    tr_df["log_trace"] = -np.log(np.maximum(p0.loss13, 1e-8) / np.maximum(b0.loss13, 1e-8))
    tr_df["raw_loss13"] = -p0.loss13
    rep.append(f"  {'reference/raw':>20s}  {'d1':>6s}  {'d4':>6s}  {'d16':>6s}  {'d64_all':>7s}  {'d64_ind':>7s}  {'d64_pan':>7s}  {'d64_tpr1':>8s}")
    for col in ["log_trace", "raw_loss13"]:
        a1 = series_auc(tr_df, col, "unit", 1)[0]
        a4 = series_auc(tr_df, col, "unit", 4)[0]
        a16 = series_auc(tr_df, col, "unit", 16)[0]
        a64, i64, p64, tpr1, _ = series_auc(tr_df, col, "unit", 64)
        rep.append(f"  {col:>20s}  {a1:6.3f}  {a4:6.3f}  {a16:6.3f}  {a64:7.3f}  {i64:7.3f}  {p64:7.3f}  {tpr1:8.3f}")

    for mtag in ["c3-mini-base", "c3-mini-planted"]:
        sub = df3[df3.model == mtag]
        orig = sub[(sub.kind == "split_shift") & (sub.val == 0)].set_index("wid")
        T = orig[["dataset", "unit", "dose"]].copy()
        for kind, vals in [("split_shift", [1, 2, 4, 8, 16]), ("left_trim", [1, 4, 16, 32])]:
            for v in vals:
                s = sub[(sub.kind == kind) & (sub.val == v)].set_index("wid")
                # positive = shifting HURTS forecast (loss increases), expected larger for memorized members
                T[f"{kind}_{v}"] = np.log(np.maximum(s.loss13, 1e-8) / np.maximum(orig.loss13, 1e-8))
        rep.append(f"  -- model: {mtag} (reference-free log(loss_shifted / loss_orig))")
        rep.append(f"  {'probe':>20s}  {'d1':>6s}  {'d4':>6s}  {'d16':>6s}  {'d64_all':>7s}  {'d64_ind':>7s}  {'d64_pan':>7s}  {'d64_tpr1':>8s}")
        for col in [c for c in T.columns if c not in ("dataset", "unit", "dose")]:
            a1 = series_auc(T, col, "unit", 1)[0]
            a4 = series_auc(T, col, "unit", 4)[0]
            a16 = series_auc(T, col, "unit", 16)[0]
            a64, i64, p64, tpr1, _ = series_auc(T, col, "unit", 64)
            rep.append(f"  {col:>20s}  {a1:6.3f}  {a4:6.3f}  {a16:6.3f}  {a64:7.3f}  {i64:7.3f}  {p64:7.3f}  {tpr1:8.3f}")
    rep.append("")

    # ---- 4. Chronos-3 clean dose-0-only CoDeC ctx
    df4 = pq.read_table(out / "c3_clean_ctx.parquet").to_pandas()
    # Keep datasets with >= 5 clean units
    df4 = df4[df4.n_clean_units >= 5].copy()
    piv4 = df4.pivot(index=["dataset", "unit", "wid", "dose"], columns="model", values=["ctx13", "ctx9"])
    C = piv4.index.to_frame(index=False)
    for m in ["c3-mini-base", "c3-mini-planted"]:
        C[f"ctx13_{m}"] = piv4[("ctx13", m)].to_numpy()
        C[f"ctx9_{m}"] = piv4[("ctx9", m)].to_numpy()
    C["ctx13_ref"] = C["ctx13_c3-mini-planted"] - C["ctx13_c3-mini-base"]
    C["ctx9_ref"] = C["ctx9_c3-mini-planted"] - C["ctx9_c3-mini-base"]
    rep.append("== 4. Chronos-3-mini CLEAN (dose-0-only) group-attention CoDeC (base must be ~0.500!)")
    rep.append(f"  {'score':>24s}  {'d1':>6s}  {'d4':>6s}  {'d16':>6s}  {'d64_all':>7s}  {'d64_ind':>7s}  {'d64_pan':>7s}  {'d64_tpr1':>8s}")
    for col in ["ctx9_c3-mini-base", "ctx9_c3-mini-planted", "ctx9_ref", "ctx13_c3-mini-base", "ctx13_c3-mini-planted", "ctx13_ref"]:
        a1 = series_auc(C, col, "unit", 1)[0]
        a4 = series_auc(C, col, "unit", 4)[0]
        a16 = series_auc(C, col, "unit", 16)[0]
        a64, i64, p64, tpr1, _ = series_auc(C, col, "unit", 64)
        rep.append(f"  {col:>24s}  {a1:6.3f}  {a4:6.3f}  {a16:6.3f}  {a64:7.3f}  {i64:7.3f}  {p64:7.3f}  {tpr1:8.3f}")

    text = "\n".join(rep) + "\n"
    (out / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
