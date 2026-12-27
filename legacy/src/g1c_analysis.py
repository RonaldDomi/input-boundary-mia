"""G1c analysis: scale search (src/measure_scale.py), written 2026-12-18 before the result. Reads outputs/.

Per target, from its log-prob curve over the scale grid g (log2 of scale / own scale):
  own        the log-prob at g = 0 (the attacks' usual set-up)
  raw_max    the highest log-prob over the grid
  peak       the sharpest local spike: max over g of lp(g) - mean(lp(g - 4 steps), lp(g + 4 steps)); a series stored
             as one exact token string should spike at its training scale. Needs no reference model.
  ref_max    max over g of planted lp(g) - base lp(g) (the base model is the exact counterfactual)
AUC of dose-k vs held-out targets of the same datasets (mean of per-dataset AUCs), for the base model (negative
control) and the planted model.

    uv run python src/g1c_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = 4


def curves(mdir):
    out = {}
    for p in sorted((mdir / "seed2").glob("*.parquet")):
        t = pq.read_table(p).to_pandas()
        out[p.stem] = t.pivot(index="target", columns="g", values="lp").sort_index(axis=1)
    return out


def feats(W):
    a = W.to_numpy()
    g0 = int(np.argmin(np.abs(W.columns.to_numpy())))
    spike = a[:, D:-D] - 0.5 * (a[:, :-2 * D] + a[:, 2 * D:])
    return pd.DataFrame({"own": a[:, g0], "raw_max": a.max(1), "peak": spike.max(1)}, index=W.index)


def main():
    plan = pq.read_table(ROOT / "outputs" / "g1_plant" / "plan.parquet").to_pandas()
    run = ROOT / "outputs" / "g1c_scale"
    B, P = curves(run / "chronos-t5-small"), curves(run / "g1_plant_final")
    rows = []
    for d in sorted(P):
        fb, fp = feats(B[d]), feats(P[d])
        ref = (P[d] - B[d]).max(axis=1)
        T = pd.DataFrame({"dataset": d, "target": fp.index, **{f"base_{c}": fb[c].to_numpy() for c in fb},
                          **{f"plant_{c}": fp[c].to_numpy() for c in fp}, "ref_max": ref.to_numpy()})
        rows.append(T)
    A = pd.concat(rows).merge(plan[["dataset", "target", "dose"]], on=["dataset", "target"])
    cols = ["base_own", "base_peak", "plant_own", "plant_raw_max", "plant_peak", "ref_max"]
    rep = ["G1c scale search: AUC of dose-k vs held-out targets (mean of per-dataset AUCs; 0.5 = none). base_* = never "
           "fine-tuned (negative control); plant_* = planted model alone, no reference; ref_max = planted minus base, "
           "best scale.", "", "  dose  " + "".join(f"{c:>15s}" for c in cols)]
    out = []
    for k in sorted(x for x in plan.dose.unique() if x > 0):
        vals = []
        for c in cols:
            per = [auc(g[g.dose == k][c], g[g.dose == 0][c]) for _, g in A.groupby("dataset")
                   if (g.dose == k).sum() >= 10 and (g.dose == 0).sum() >= 10]
            vals.append(np.mean(per)); out.append(dict(dose=k, score=c, auc=np.mean(per)))
        rep.append(f"  {k:4d}  " + "".join(f"{v:15.3f}" for v in vals))
    o = ROOT / "outputs" / "g1c_analysis"; o.mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(o / "auc.csv", index=False); A.to_parquet(o / "targets.parquet")
    (o / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
