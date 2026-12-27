"""Analysis of DN1 (denoising) and ES1 (target-edit sweep), written 2026-12-18 before any job result
(jobs/make_dn_configs.py; docs/missing-counterparts.md rows 20-21). Reads outputs/ only.

DN1. Per target: Δ_same = mean log-prob of the target values (first value left out) with one same-dataset context
     minus without, averaged over the 5 context draws. Per dataset: share score = share of targets with Δ_same < 0.
     Member vs non-member AUC over the 20 vs 23 named datasets (the NH2 primary), for raw data (outputs/nh2_small_s5)
     and each smoothing variant.
ES1. Per target and edit size a: drop = mean log-prob of values 33-63 of the raw target minus the same values after
     value 32 was moved by a standard deviations (no context). Sharpness of a target = mean drop over the six sizes;
     a large drop means the model's prediction of what follows depends on that one value. Per dataset: mean
     sharpness; member vs non-member AUC (members expected sharper if they sit at a sharp low point of the loss).
     Also the drop per size (the sweep's shape) for members and non-members.

    uv run python src/dn_es_analysis.py   -> outputs/dn_es_analysis/report.txt, dn_scores.csv, es_scores.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc, perm_p  # noqa: E402
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "dn_es_analysis"
VARIANTS = ["raw"] + [f"{a}_w{w}" for a in ["both", "target", "context"] for w in [5, 15]]
SIZES = ["m2", "m1", "m0.5", "p0.5", "p1", "p2"]
MIN_N = 30


def lp_dir(variant, tag="chronos-t5-small"):
    run = "nh2_small_s5" if variant == "raw" else f"dn1_{variant}"
    return ROOT / "outputs" / run / tag / "seed2" / "logprobs"


def share_table(variant):
    rows = []
    for p in sorted(lp_dir(variant).glob("*.parquet")):
        t = pq.read_table(p, columns=["target", "run", "condition", "logprobs"]).to_pandas()
        t = t[t.condition.isin(["none", "same"])]
        t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[1:])))
        none = t[t.condition == "none"].set_index("target").lp
        s = t[t.condition == "same"]
        d = (s.lp.to_numpy() - none.reindex(s.target).to_numpy())
        delta = pd.Series(d, index=s.target.to_numpy()).groupby(level=0).mean()
        rows.append(dict(dataset=p.stem, label=ALL_DATASETS[p.stem]["label"], n=len(delta),
                         share=float((delta < 0).mean()), mean_d=float(delta.mean()), base_lp=float(none.mean())))
    return pd.DataFrame(rows).assign(variant=variant)


def mem_non(D, col):
    A = D[D.label.isin(["seen", "unseen"]) & (D.n >= MIN_N)]
    return A[A.label == "seen"][col], A[A.label == "unseen"][col]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rep = ["DN1 + ES1 (Chronos-T5-small unless stated, the NH2 targets, first value left out)", ""]

    have = [v for v in VARIANTS if lp_dir(v).exists() and any(lp_dir(v).glob("*.parquet"))]
    DN = pd.concat([share_table(v) for v in have], ignore_index=True)
    DN.to_csv(OUT / "dn_scores.csv", index=False)
    rep += ["== DN1: share score AUC (member > non-member) per smoothing variant (raw = NH2 main run)",
            "  variant       AUC    p       mean share members / non-members   mean no-context log-prob m / n"]
    for v in have:
        D = DN[DN.variant == v]
        m, n = mem_non(D, "share")
        a, p = perm_p(m, n, rng, 20_000)
        bm, bn = mem_non(D, "base_lp")
        rep.append(f"  {v:12s} {a:.3f}  {p:.4f}   {m.mean():.3f} / {n.mean():.3f}"
                   f"                       {bm.mean():.3f} / {bn.mean():.3f}   ({len(m)} vs {len(n)})")
    tw = DN[DN.label == "fresh-seen-source"].pivot(index="dataset", columns="variant", values="share")
    if len(tw):
        rep += ["", "  twins (2026 data of member sources), share score per variant:"]
        rep += ["    " + l for l in tw[[v for v in have if v in tw]].round(3).to_string().splitlines()]

    rep += ["", "== ES1: sharpness = drop in mean log-prob of values 33-63 when value 32 is moved (mean over 6 sizes)"]
    es = []
    root = ROOT / "outputs" / "es1_edits"
    for tag in ["chronos-t5-small", "chronos-t5-large"]:
        if not (root / tag / "seed2" / "logprobs").exists():
            rep.append(f"  {tag}: no outputs")
            continue
        E = edit_table_at(root, tag)
        es.append(E)
        m, n = mem_non(E, "sharpness")
        a, p = perm_p(m, n, rng, 20_000)
        rep.append(f"  {tag}: AUC(member sharper) {a:.3f}  p {p:.4f}  mean sharpness {m.mean():.4f} / {n.mean():.4f}"
                   f"  ({len(m)} vs {len(n)})")
        rep.append("    drop per edit size (mean over datasets), members | non-members:")
        for s in SIZES:
            dm, dn = mem_non(E, f"drop_{s}")
            rep.append(f"      {s:5s} {dm.mean():+.4f} | {dn.mean():+.4f}")
        tws = E[E.label == "fresh-seen-source"]
        if len(tws):
            rep.append("    twins: " + ", ".join(f"{d} {v:.4f}" for d, v in zip(tws.dataset, tws.sharpness)))
    if es:
        pd.concat(es, ignore_index=True).to_csv(OUT / "es_scores.csv", index=False)
    (OUT / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


def edit_table_at(root, tag):
    rows = []
    for p in sorted((root / tag / "seed2" / "logprobs").glob("*.parquet")):
        t = pq.read_table(p, columns=["target", "condition", "logprobs"]).to_pandas()
        t["after"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[33:])))
        W = t.pivot(index="target", columns="condition", values="after")
        drops = {s: (W["none"] - W[f"edit_{s}"]) for s in SIZES}
        sharp = pd.concat(drops, axis=1).mean(axis=1)
        rows.append(dict(dataset=p.stem, label=ALL_DATASETS[p.stem]["label"], n=len(W), tag=tag,
                         sharpness=float(sharp.mean()), sharp_median=float(sharp.median()),
                         **{f"drop_{s}": float(drops[s].mean()) for s in SIZES}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
