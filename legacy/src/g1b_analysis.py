"""G1b analysis: where the planted memory is readable (jobs/g1b.sh). Reads outputs/g1b_split and outputs/g1_plant.

Per target and condition: mean log-prob (first value left out) on the planted model minus the base model (the exact
counterfactual). AUC of dose-k vs held-out targets (mean of per-dataset AUCs). Conditions, all with the target binned
with the scale of its own 512-value history (the training tokens): oracle (after that history), own64 (after its
last 64 values), other_hist (after another target's history), alone_hscale (no history); none = alone with its own
scale (the attacks' set-up).

    uv run python src/g1b_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONDS = ["oracle", "own64", "other_hist", "alone_hscale", "none"]


def scores(mdir):
    out = []
    for p in sorted((mdir / "seed2" / "logprobs").glob("*.parquet")):
        t = pq.read_table(p, columns=["target", "condition", "logprobs"]).to_pandas()
        t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[1:])))
        out.append(t.pivot(index="target", columns="condition", values="lp").reset_index().assign(dataset=p.stem))
    return pd.concat(out)


def main():
    plan = pq.read_table(ROOT / "outputs" / "g1_plant" / "plan.parquet").to_pandas()
    run = ROOT / "outputs" / "g1b_split"
    B, P = scores(run / "chronos-t5-small"), scores(run / "g1_plant_final")
    R = P.merge(B, on=["dataset", "target"], suffixes=("", "_base")).merge(plan[["dataset", "target", "dose"]], on=["dataset", "target"])
    rep = ["G1b: planted minus base log-prob, AUC of dose-k vs held-out targets (mean of per-dataset AUCs; 0.5 = none)", "",
           "  dose   " + "  ".join(f"{c:>13s}" for c in CONDS)]
    rows = []
    for k in sorted(d for d in plan.dose.unique() if d > 0):
        cells = []
        for c in CONDS:
            R["x"] = R[c] - R[c + "_base"]
            per = [auc(g[g.dose == k].x, g[g.dose == 0].x) for _, g in R.groupby("dataset") if (g.dose == k).sum() >= 10 and (g.dose == 0).sum() >= 10]
            cells.append(np.mean(per)); rows.append(dict(dose=k, condition=c, auc=np.mean(per), n_datasets=len(per)))
        rep.append(f"  {k:4d}   " + "  ".join(f"{v:13.3f}" for v in cells))
    out = ROOT / "outputs" / "g1b_analysis"; out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "auc.csv", index=False)
    (out / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
