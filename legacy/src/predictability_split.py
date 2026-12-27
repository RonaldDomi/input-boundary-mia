"""Predictability split of the NH2 share score (missing-counterparts row 21), written 2026-12-18 before any number.

Question: does the member / non-member gap vanish on hard-to-predict series (the "too noisy to show memory" idea)?
The expected shape from the literature review (section C) is an inverted U: no gap on very regular series, no gap on
very noisy ones, the largest gap in between.

Input: the per-target table of the blind baseline (data/blind_target_features.parquet: NH2 Chronos-T5-small, S5,
seed 2, first value left out), which holds each target's seed-averaged Δ_same and the spectral entropy of its 64
scored values (0 = one clean cycle, 1 = white noise). No model run.

Per bin of spectral entropy (bin edges = quantiles over all member and non-member targets):
  dataset level  share score of each dataset's targets in the bin (datasets with at least MIN_N targets there),
                 AUC(member > non-member) with a one-sided label-permutation p (the NH2 primary, inside one bin)
  target level   AUC(member target more hurt than non-member target) over pooled targets (descriptive only:
                 targets of one dataset are not independent)

    uv run python src/predictability_split.py   -> outputs/predictability_split/report.txt, bins.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc, perm_p  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "blind_target_features.parquet"
OUT = ROOT / "outputs" / "predictability_split"
MIN_N = 20


def split(F, n_bins, rng):
    A = F[F.label.isin(["seen", "unseen"])].copy()
    edges = np.quantile(A.spec_ent, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    A["bin"] = pd.cut(A.spec_ent, edges, labels=False)
    rows = []
    for b, g in A.groupby("bin"):
        D = g.groupby("dataset").agg(label=("label", "first"), n=("delta_same", "size"),
                                     share=("delta_same", lambda d: float((d < 0).mean())))
        D = D[D.n >= MIN_N]
        mem, non = D[D.label == "seen"].share, D[D.label == "unseen"].share
        a, p = perm_p(mem, non, rng, 20_000) if len(mem) and len(non) else (np.nan, np.nan)
        rows.append(dict(bins=n_bins, bin=int(b), ent_lo=float(g.spec_ent.min()), ent_hi=float(g.spec_ent.max()),
                         targets_member=int((g.label == "seen").sum()), targets_non=int((g.label == "unseen").sum()),
                         datasets_member=len(mem), datasets_non=len(non),
                         share_member=float(mem.mean()), share_non=float(non.mean()),
                         auc_dataset=a, p_dataset=p,
                         auc_target=auc(-g[g.label == "seen"].delta_same, -g[g.label == "unseen"].delta_same)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    F = pd.read_parquet(FEATURES)
    rng = np.random.default_rng(0)
    A = F[F.label.isin(["seen", "unseen"])]
    D = A.groupby("dataset").agg(label=("label", "first"), share=("delta_same", lambda d: float((d < 0).mean())))
    a_all, p_all = perm_p(D[D.label == "seen"].share, D[D.label == "unseen"].share, rng, 20_000)
    T = pd.concat([split(F, k, rng) for k in (3, 5)], ignore_index=True)
    T.to_csv(OUT / "bins.csv", index=False)
    ent = A.groupby("dataset").agg(label=("label", "first"), ent=("spec_ent", "median"))
    rep = [f"Predictability split of the NH2 share score (Chronos-T5-small, S5, first value left out); "
           f"{len(A):,} targets of {D.label.eq('seen').sum()} member and {D.label.eq('unseen').sum()} non-member datasets",
           f"Spectral entropy of the 64 scored values: 0 = one clean cycle, 1 = white noise. Datasets need >= {MIN_N} "
           f"targets in a bin to count there.",
           "", f"All targets (the NH2 primary, recomputed): dataset AUC {a_all:.3f}  p {p_all:.4f}",
           f"Median entropy per dataset: members {ent[ent.label == 'seen'].ent.median():.3f}, "
           f"non-members {ent[ent.label == 'unseen'].ent.median():.3f}; "
           f"AUC(member entropy > non-member) {auc(ent[ent.label == 'seen'].ent, ent[ent.label == 'unseen'].ent):.3f}",
           ""]
    cols = ["bin", "ent_lo", "ent_hi", "datasets_member", "datasets_non", "share_member", "share_non",
            "auc_dataset", "p_dataset", "auc_target"]
    for k in (3, 5):
        rep += [f"== {k} bins (low entropy = predictable)"] + ["  " + l for l in
                T[T.bins == k][cols].round(3).to_string(index=False).splitlines()] + [""]
    (OUT / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
