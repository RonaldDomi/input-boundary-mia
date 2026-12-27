"""Local CPU statistical repair & audit verification script.

Computes publication-ready statistics directly from outputs/ (zero hardcoded numbers):
  1. Part 1 (Sec. 2) dataset-level cluster bootstrap 95% CIs from outputs/nh2_analysis/ + blind baseline CSV.
  2. Section 6 released-model exact DeLong 95% CIs, per-pair breakdown (avoiding pooled vs pair-mean mismatch),
     and both window-level MDE and per-pair range.
  3. Section 2 multi-model confound collapse across all released models (including 0%-real Chronos-2-Synth).
  4. Tao & Shokri per-token mean Delta-NLL on Chronos-T5.
  5. Standardized 3-seed controlled architecture ladder (auc_mean ± sd, strictly gated).

    uv run python src/stats_repair.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

import eval_utils as EU

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def main():
    lines = ["=== Statistical Repair & Audit Verification Summary ===\n"]

    # 0. Part 1 Dataset-Level Cluster Bootstrap CIs (from outputs/nh2_analysis/) & Blind Baseline
    nh2_csv = OUT / "nh2_analysis" / "summary_small.csv"
    if not nh2_csv.exists():
        cands = sorted((OUT / "nh2_analysis").glob("*.csv")) if (OUT / "nh2_analysis").exists() else []
        nh2_csv = cands[0] if cands else None
    if nh2_csv and nh2_csv.exists():
        df_nh2 = pd.read_csv(nh2_csv)
        if {"label", "share"}.issubset(df_nh2.columns) or {"side", "share"}.issubset(df_nh2.columns):
            lcol = "label" if "label" in df_nh2.columns else "side"
            m_ds = df_nh2[df_nh2[lcol].astype(str).str.lower().isin(["seen", "member", "m", "1"])]["share"]
            n_ds = df_nh2[df_nh2[lcol].astype(str).str.lower().isin(["unseen", "nonmember", "non-member", "n", "0"])]["share"]
            pt, lo, hi = EU.dataset_cluster_bootstrap_ci(m_ds, n_ds, n_boot=5000, seed=0)
            lines.append("== Part 1 (NH2 Chronos-T5-small) Dataset-Level Cluster Bootstrap 95% CI ==")
            lines.append(f"  source={nh2_csv.relative_to(ROOT)}  N_m_datasets={len(m_ds)}  N_n_datasets={len(n_ds)}  "
                         f"AUC={pt:.3f}  95%-cluster-CI=[{lo:.3f}, {hi:.3f}]\n")

    bb_csv = ROOT / "data" / "blind_baseline_summary.csv"
    if bb_csv.exists():
        lines.append("== Part 1 Model-Free Blind Baseline (data/blind_baseline_summary.csv) ==")
        lines.append(pd.read_csv(bb_csv).to_string(index=False))
        lines.append("")

    # 1. Section 6 Released-Model DeLong SEs, Matched Estimator CIs & Per-Pair Breakdown
    rel_dir = OUT / "released_audit_v2"
    if rel_dir.exists():
        lines.append("== Released-Model Framing Audit (2026 Matched Twins — Matched Estimator & Per-Pair Range) ==")
        for pq_p in sorted(rel_dir.glob("*_twins_matched.parquet")):
            model = pq_p.name.replace("_twins_matched.parquet", "")
            df = pd.read_parquet(pq_p)
            # Restrict strictly to balanced pairs (M>=5 and N>=5)
            keep_pairs = [p for p, g in df.groupby("pair") if (g.side == "M").sum() >= 5 and (g.side == "N").sum() >= 5]
            df = df[df.pair.isin(keep_pairs)]
            m = df[df.side == "M"]["framing_probe"]
            n = df[df.side == "N"]["framing_probe"]
            theta, se = EU.delong_auc_se(m, n)
            per = {}
            for pkey, g in df.groupby("pair"):
                th_p, _ = EU.delong_auc_se(g[g.side == "M"]["framing_probe"], g[g.side == "N"]["framing_probe"])
                if np.isfinite(th_p):
                    per[pkey] = th_p
            p_vals = list(per.values())
            mde95_win = 0.50 + 3.605 * se
            pair_str = ", ".join(f"{k}={v:.3f}" for k, v in sorted(per.items()))
            lines.append(
                f"  {model:20s}  pooled={theta:.3f} ± {1.96*se:.3f} (SE={se:.4f}, N_m={len(m)}, N_n={len(n)}, "
                f"win-MDE95={mde95_win:.3f}) | pair_mean={np.mean(p_vals):.3f} ({len(p_vals)} pairs: {pair_str})"
            )
        lines.append("")

        lines.append("== Section 2 Multi-Model Confound Collapse (sNaive-Calibrated Loss AUC, Exact DeLong 95% CIs) ==")
        for model in ["chronos-t5-small", "chronos-t5-large", "chronos-bolt-base", "chronos-3-large",
                      "timesfm-2.0-500m", "moirai-1.1-R-base", "chronos-2-synth"]:
            parts = []
            for sname in ["unmatched", "nonmem_vs_nonmem", "twins_matched"]:
                p = rel_dir / f"{model}_{sname}.parquet"
                if not p.exists():
                    continue
                df = pd.read_parquet(p)
                if sname == "twins_matched":
                    kp = [pk for pk, g in df.groupby("pair") if (g.side == "M").sum() >= 5 and (g.side == "N").sum() >= 5]
                    df = df[df.pair.isin(kp)]
                th, se = EU.delong_auc_se(df[df.side == "M"]["snaive_cal"], df[df.side == "N"]["snaive_cal"])
                parts.append(f"{sname}={th:.3f}±{1.96*se:.3f}")
            if parts:
                lines.append(f"  {model:20s}  " + " | ".join(parts))
        lines.append("")

    # 2. Tao & Shokri Per-Token Mean Delta-NLL on Chronos-T5
    tao_p = OUT / "visual_probes" / "tao_shokri_pertoken_t5.csv"
    if tao_p.exists():
        lines.append("== Tao & Shokri (2025) Per-Token Mean Delta-NLL (Chronos-T5, Paired Within-Series) ==")
        lines.append(pd.read_csv(tao_p).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        lines.append("")

    # 3. Controlled Ladder Summary (preferring health-gated Wave B outputs when present)
    lines.append("== Controlled 3-Seed Architecture Ladder (Standardized auc_mean ± sd @ 64 copies) ==")
    ladders = [
        ("Pythia-160M (Text)", ["text_control_pythia160m", "text_anchor_pythia160m"]),
        ("Pythia-410M (Text)", ["text_control_pythia410m_clean", "text_control_pythia410m"]),
        ("Qwen2.5-0.5B (Text)", ["text_control_qwen05b_clean", "text_control_qwen05b"]),
        ("Chronos-T5-small", ["bridge_t5_3seed", "ladder_t5"]),
        ("Chronos-Bolt-small", ["ladder_bolt"]),
        ("Chronos-3-small", ["gated_ladder_c3", "ladder_c3"]),
        ("TimesFM-2.0-500m", ["gated_ladder_timesfm", "ladder_timesfm"]),
        ("Moirai-1.1-R-base", ["gated_ladder_moirai", "ladder_moirai"]),
    ]
    for label, cands in ladders:
        for d in cands:
            p = OUT / d / "report_agg.csv"
            if p.exists():
                df = pd.read_csv(p)
                d64 = df[df.dose == 64]
                if "arm" in d64.columns:
                    d64 = d64[d64.arm == "exact"]
                lines.append(f"  -- {label} (source: outputs/{d}) --")
                keep = [c for c in ["score", "auc_mean", "auc_sd", "tpr1_mean", "drift_d0", "ppl_d0"] if c in d64.columns]
                lines.append(d64[keep].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
                lines.append("")
                break

    txt = "\n".join(lines) + "\n"
    (OUT / "stats_repair_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
