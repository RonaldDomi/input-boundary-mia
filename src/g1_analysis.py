"""G1 analysis: planted series at known doses (src/plant_ts.py), written 2026-12-18 before the result. Reads outputs/.

Per target (first value left out, as NH2):
  loss      mean log-prob of the target alone (condition none); members expected higher
  share     Δ_same = log-prob with one same-dataset context minus alone, averaged over the 5 draws; members expected
            more hurt (the share score counts Δ < 0), so the attack score is -Δ
  edit      sharpness: loss increase on values 33-63 when value 32 is moved (mean over the edit sizes); members
            expected sharper
  oracle    log-prob of the target after its own 512 preceding values, the training example itself: the planting
            check, not an attack
For each model (base = never fine-tuned, the negative control; planted) and each dose k > 0: AUC of each score,
targets of dose k vs held-out targets (dose 0) of the same datasets, as the mean of per-dataset AUCs (datasets with
at least 10 targets on both sides) and pooled; and the dataset-level share score of dose-k targets vs dose-0 targets
(mean over datasets of share_k - share_0).

    uv run python src/g1_analysis.py [score_dir] [plan_dir]   (default outputs/g1_score, outputs/g1_plant)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCORES = ["loss", "share", "edit", "oracle"]


def target_scores(path):
    t = pq.read_table(path, columns=["target", "run", "condition", "logprobs"]).to_pandas()
    lp = lambda v, a=1, b=None: float(np.mean(np.asarray(v)[a:b]))
    t["lp"] = t.logprobs.map(lp)
    one = t[t.run == -1].pivot(index="target", columns="condition", values="lp")
    T = pd.DataFrame({"loss": one["none"]})
    if "oracle" in one:
        T["oracle"] = one["oracle"]
    s = t[t.condition == "same"]
    if len(s):
        d = s.lp.to_numpy() - one["none"].reindex(s.target).to_numpy()
        T["delta"] = pd.Series(d, index=s.target.to_numpy()).groupby(level=0).mean()
        T["share"] = -T["delta"]
    edits = [c for c in one.columns if str(c).startswith("edit_")]
    if edits:
        after = t[t.run == -1].copy()
        after["a"] = after.logprobs.map(lambda v: lp(v, 33))
        A = after.pivot(index="target", columns="condition", values="a")
        T["edit"] = pd.concat([A["none"] - A[e] for e in edits], axis=1).mean(axis=1)
    return T


def main(score_dir="outputs/g1_score", plan_dir="outputs/g1_plant"):
    score_dir, plan_dir = ROOT / score_dir, ROOT / plan_dir
    plan = pq.read_table(plan_dir / "plan.parquet").to_pandas()
    out = ROOT / "outputs" / ("g1_analysis" if score_dir.name == "g1_score" else score_dir.name + "_analysis")
    out.mkdir(parents=True, exist_ok=True)
    doses = sorted(d for d in plan.dose.unique() if d > 0)
    rep, rows = [f"G1 planted series: {score_dir.relative_to(ROOT)}, plan {plan_dir.relative_to(ROOT)}; "
                 f"{len(plan)} targets in {plan.dataset.nunique()} datasets; per dose "
                 + ", ".join(f"{d}: {int((plan.dose == d).sum())}" for d in [0] + doses), ""], []
    for mdir in sorted(p for p in score_dir.iterdir() if p.is_dir()):
        allT = []
        for p in sorted((mdir / "seed2" / "logprobs").glob("*.parquet")):
            T = target_scores(p).reset_index().assign(dataset=p.stem)
            allT.append(T)
        if not allT:
            continue
        A = pd.concat(allT).merge(plan[["dataset", "target", "dose"]], on=["dataset", "target"], how="left")
        assert A.dose.notna().all(), "targets without a plan entry: target selection differs"
        A.to_parquet(out / f"targets_{mdir.name}.parquet")
        rep.append(f"== model {mdir.name}")
        rep.append("  dose   " + "  ".join(f"{s:>16s}" for s in SCORES if s in A) + "   share score k - 0")
        for k in doses:
            cells = []
            for s in [x for x in SCORES if x in A]:
                per = [auc(g[g.dose == k][s], g[g.dose == 0][s]) for _, g in A.groupby("dataset")
                       if (g.dose == k).sum() >= 10 and (g.dose == 0).sum() >= 10]
                pooled = auc(A[A.dose == k][s], A[A.dose == 0][s])
                cells.append(f"{np.mean(per) if per else np.nan:.3f} ({pooled:.3f})")
                rows.append(dict(model=mdir.name, dose=k, score=s, auc_mean=np.mean(per) if per else np.nan,
                                 auc_pooled=pooled, n_datasets=len(per)))
            sh = ""
            if "delta" in A:
                dd = [float((g[g.dose == k].delta < 0).mean() - (g[g.dose == 0].delta < 0).mean())
                      for _, g in A.groupby("dataset") if (g.dose == k).sum() >= 10 and (g.dose == 0).sum() >= 10]
                sh = f"{np.mean(dd):+.3f}" if dd else ""
            rep.append(f"  {k:4d}   " + "  ".join(f"{c:>16s}" for c in cells) + f"   {sh}")
        rep.append("")
    # reference scores: the base model is each target's exact counterfactual (the same model without planting), so
    # planted minus base is a calibrated score; and Δ from contexts whose series was not planted ("clean")
    tabs = {p.stem.replace("targets_", ""): pd.read_parquet(p) for p in out.glob("targets_*.parquet") if p.stem != "targets_reference"}
    base_key = next((k for k in tabs if k.startswith("chronos-t5")), None)
    plant_key = next((k for k in tabs if k != base_key), None)
    if base_key and plant_key:
        B, P = tabs[base_key], tabs[plant_key]
        R = P.merge(B, on=["dataset", "target", "dose"], suffixes=("", "_base"))
        R["loss_ref"] = R["loss"] - R["loss_base"]
        if "oracle" in R:
            R["oracle_ref"] = R["oracle"] - R["oracle_base"]
        if "share" in R:
            R["share_ref"] = R["share"] - R["share_base"]
        if "edit" in R:
            R["edit_ref"] = R["edit"] - R["edit_base"]
        refs = [c for c in ["oracle_ref", "loss_ref", "share_ref", "edit_ref"] if c in R]
        rep.append("== reference-calibrated scores (planted minus base model, per target)")
        rep.append("  dose   " + "  ".join(f"{c:>16s}" for c in refs) + "   readout of the trace: (AUC - 0.5) / (oracle_ref AUC - 0.5)")
        for k in doses:
            per = {}
            for c in refs:
                v = [auc(g[g.dose == k][c], g[g.dose == 0][c]) for _, g in R.groupby("dataset")
                     if (g.dose == k).sum() >= 10 and (g.dose == 0).sum() >= 10]
                per[c] = np.mean(v) if v else np.nan
                rows.append(dict(model="reference", dose=k, score=c, auc_mean=per[c],
                                 auc_pooled=auc(R[R.dose == k][c], R[R.dose == 0][c]), n_datasets=len(v)))
            tr = per.get("oracle_ref", np.nan) - 0.5
            ro = "  ".join(f"{c.replace('_ref', '')} {(per[c] - 0.5) / tr:+.2f}" for c in refs if c != "oracle_ref") if tr > 0.02 else "trace too small"
            rep.append(f"  {k:4d}   " + "  ".join(f"{per[c]:16.3f}" for c in refs) + f"   {ro}")
        rep.append("")
        R.to_parquet(out / "targets_reference.parquet")
    rep.append("AUC: dose-k targets vs held-out targets of the same datasets; mean of per-dataset AUCs (pooled in "
               "brackets); 0.5 = no difference. Base model = negative control (expected 0.5 everywhere). oracle = "
               "the training example itself, the planting check; oracle_ref = the stored trace.")
    pd.DataFrame(rows).to_csv(out / "auc.csv", index=False)
    (out / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(*sys.argv[1:])
