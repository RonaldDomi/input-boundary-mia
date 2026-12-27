"""G2 analysis: planted documents at known doses in Pythia-70M (src/plant_text.py), the text side of G1.
Written 2026-12-18 before the result. Reads outputs/.

Per target (CoDeC skip: predictions 11..end):
  loss    mean log-prob of the target alone. A planted document was trained exactly as it is scored here, so on
          text the loss is also the planting check (G1's oracle row).
  share   Δ = log-prob with one example of the same dataset in front minus alone, averaged over the 5 draws;
          attack score -Δ (members expected more hurt, as CoDeC).
For the base model (negative control), the planted model, and the reference score (planted minus base, the exact
counterfactual): AUC of dose-k targets vs held-out targets (dose 0) of the same datasets, mean of per-dataset AUCs
(pooled in brackets); readout of the trace = (share_ref AUC - 0.5) / (loss_ref AUC - 0.5).

    uv run python src/g2_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SKIP = 10


def target_scores(model_dir, dataset):
    t = pd.concat([pq.read_table(p, columns=["target", "run", "mode", "logprobs"]).to_pandas()
                   for p in sorted((model_dir / "logprobs" / dataset).glob("shard-*.parquet"))])
    t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[SKIP:])) if len(v) > SKIP else np.nan)
    none = t[t["mode"] == "none"].set_index("target").lp
    ex = t[t["mode"] == "examples"]
    d = pd.Series(ex.lp.to_numpy() - none.reindex(ex.target).to_numpy(), index=ex.target.to_numpy()).groupby(level=0).mean()
    return pd.DataFrame({"loss": none, "delta": d, "share": -d}).reset_index().rename(columns={"index": "target"})


def table(T, doses, cols):
    lines = []
    for k in doses:
        cells = []
        for c in cols:
            per = [auc(g[g.dose == k][c].dropna(), g[g.dose == 0][c].dropna()) for _, g in T.groupby("dataset")
                   if (g.dose == k).sum() >= 10 and (g.dose == 0).sum() >= 10]
            cells.append((np.mean(per) if per else np.nan, auc(T[T.dose == k][c].dropna(), T[T.dose == 0][c].dropna())))
        lines.append((k, cells))
    return lines


def main():
    plan = pq.read_table(ROOT / "outputs" / "g2_plant" / "plan.parquet").to_pandas()
    out = ROOT / "outputs" / "g2_analysis"
    out.mkdir(parents=True, exist_ok=True)
    doses = sorted(d for d in plan.dose.unique() if d > 0)
    tabs = {}
    for name in ["pythia-70m", "planted"]:
        mdir = ROOT / "outputs" / "g2_score" / name
        T = pd.concat([target_scores(mdir, d).assign(dataset=d) for d in sorted(plan.dataset.unique())
                       if (mdir / "logprobs" / d).exists()])
        tabs[name] = T.merge(plan[["dataset", "target", "dose"]], on=["dataset", "target"], how="left")
        assert tabs[name].dose.notna().all(), "targets without a plan entry: target selection differs"
    R = tabs["planted"].merge(tabs["pythia-70m"], on=["dataset", "target", "dose"], suffixes=("", "_base"))
    R["loss_ref"] = R["loss"] - R["loss_base"]
    R["share_ref"] = R["share"] - R["share_base"]
    R.to_parquet(out / "targets_reference.parquet")
    rep = [f"G2 planted documents, Pythia-70M; {len(plan)} targets in {plan.dataset.nunique()} datasets; per dose "
           + ", ".join(f"{d}: {int((plan.dose == d).sum())}" for d in [0] + doses), ""]
    for name, T, cols in [("base model (negative control)", tabs["pythia-70m"], ["loss", "share"]),
                          ("planted model", tabs["planted"], ["loss", "share"]),
                          ("reference (planted minus base)", R, ["loss_ref", "share_ref"])]:
        rep.append(f"== {name}")
        rep.append("  dose   " + "  ".join(f"{c:>16s}" for c in cols) + ("   readout of the trace (share)" if name.startswith("reference") else ""))
        for k, cells in table(T, doses, cols):
            extra = ""
            if name.startswith("reference") and cells[0][0] - 0.5 > 0.02:
                extra = f"   {(cells[1][0] - 0.5) / (cells[0][0] - 0.5):+.2f}"
            rep.append(f"  {k:4d}   " + "  ".join(f"{m:.3f} ({p:.3f})".rjust(16) for m, p in cells) + extra)
        rep.append("")
    rep.append("AUC: dose-k targets vs held-out targets of the same datasets; mean of per-dataset AUCs (pooled in "
               "brackets); 0.5 = no difference. On text the loss is also the planting check: the document was trained "
               "exactly as scored.")
    (out / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
