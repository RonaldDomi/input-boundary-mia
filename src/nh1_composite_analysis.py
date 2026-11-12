"""Composite datasets in the existing NH1 S5 run (Chronos-T5-small). Exploratory, written after the S5 results were known.

Three questions, answered from outputs/nh1_small_s5 (no model run):
  1. Does seen vs unseen still separate among uniform datasets alone (composition as a confound)?
  2. M4 siblings: how do the unseen M4 quarterly/yearly score next to the seen M4 frequencies?
  3. Within composites, does a context from the target's own part (same M4 domain, same KDD pollutant, ...) behave
     differently from a context from another part? The NH1 contexts were drawn from the whole dataset, so both kinds
     occur; which part each context came from is rebuilt from the seeded selection in measure_nohist (checked against
     the stored number of observed context values and same-series flag).

Grouping rule, fixed before computing: a dataset is COMPOSITE if its series measure different quantities or come from
different origins (M4: competition collection of 6 domains; KDD Cup 2018: 6 pollutants; weather: 4 quantities; FRED-MD:
~100 different indicators; tourism: collection). One quantity at many places or for many products is UNIFORM.
Sensitivity: also count "one quantity, several product/provider groups" (M5, Dominick, rideshare) as composite.

    uv run python src/nh1_composite_analysis.py      -> outputs/nh1_analysis/composite/
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_nohist as M  # noqa: E402
from ts_data import ALL_DATASETS, _chronos_files  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "outputs" / "nh1_small_s5" / "chronos-t5-small"
OUT = ROOT / "outputs" / "nh1_analysis" / "composite"
SKIP = 1                                       # primary: the first target value left out
COMPOSITE = {"m4_hourly", "m4_daily", "m4_weekly", "m4_monthly", "m4_quarterly", "m4_yearly", "kdd_cup_2018",
             "weather", "fred_md", "tourism_monthly"}
GROUPED = {"m5", "dominick", "rideshare"}      # sensitivity only
PART = {"m4_daily": "category", "m4_weekly": "category", "m4_monthly": "category", "m4_quarterly": "category",
        "m4_yearly": "category", "kdd_cup_2018": "measurement", "weather": "subset", "m5": "cat_id",
        "rideshare": "provider_name"}          # metadata column that names a series' part


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def experiments(name):
    """One row per (seed, target, run) with Δ_same (skip SKIP) and the stored context length."""
    rows = []
    for seed_dir in sorted(RUN.glob("seed*")):
        t = pq.read_table(seed_dir / "logprobs" / f"{name}.parquet",
                          columns=["target", "run", "condition", "context_values", "ctx_same_series", "logprobs"]).to_pandas()
        t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[SKIP:])))
        base = t[t.condition == "none"].set_index("target").lp
        s = t[t.condition == "same"].copy()
        s["delta"] = s.lp.to_numpy() - base.reindex(s.target).to_numpy()
        s["seed"] = int(seed_dir.name.removeprefix("seed"))
        rows.append(s[["seed", "target", "run", "context_values", "ctx_same_series", "delta"]])
    return pd.concat(rows, ignore_index=True)


def parts(name):
    files = _chronos_files(ALL_DATASETS[name]["path"])
    return pd.concat([pd.read_parquet(f, columns=[PART[name]]) for f in files], ignore_index=True)[PART[name]].to_numpy()


def matched(name, X):
    """Add the target's and the context's part to every experiment, rebuilding the context choice."""
    S = M.trained_series(name)
    dps = M.datapoints(S)
    lab = parts(name)
    out = []
    for seed_dir in sorted(RUN.glob("seed*")):
        seed = int(seed_dir.name.removeprefix("seed"))
        tg = pq.read_table(seed_dir / "targets" / f"{name}.parquet").to_pandas().set_index("target")
        for i, r in tg.iterrows():
            for run in range(5):
                rng = np.random.default_rng([zlib.crc32(name.encode()), seed, run, int(i), 1])
                (j, s), ctx = M.pick_datapoint(S, dps, rng, (int(r.pool_index), int(r.start)))
                out.append(dict(seed=seed, target=int(i), run=run, rebuilt_len=int(np.isfinite(ctx[-512:]).sum()),
                                rebuilt_same_series=int(j == int(r.pool_index)),
                                target_part=lab[int(r.pool_index)], context_part=lab[j]))
    Y = X.merge(pd.DataFrame(out), on=["seed", "target", "run"], how="left", validate="one_to_one")
    bad = ((Y.rebuilt_len != Y.context_values) | (Y.rebuilt_same_series != Y.ctx_same_series)).sum()
    assert bad == 0, f"{name}: {bad} rebuilt contexts differ from the stored ones (observed length or same-series flag)"
    Y["same_part"] = Y.target_part == Y.context_part
    return Y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.read_csv(ROOT / "outputs" / "nh1_analysis" / "dataset_scores_skip1.csv")
    D = D[D.version == "s5"].copy()
    D["kind"] = np.where(D.dataset.isin(COMPOSITE), "composite", "uniform")
    D["kind_wide"] = np.where(D.dataset.isin(COMPOSITE | GROUPED), "composite", "uniform")
    lines = ["NH1 S5, Chronos-T5-small, skip 1 (exploratory; grouping rule in the script docstring)", ""]

    lines.append("== 1. Share score AUC (seen > unseen) within uniform / composite datasets")
    for col in ["kind", "kind_wide"]:
        for k in ["uniform", "composite"]:
            g = D[D[col] == k]
            s, u = g[g.label == "seen"], g[g.label == "unseen"]
            lines.append(f"  {col:9s} {k:9s} seen {len(s):2d} unseen {len(u):2d}  AUC {auc(s.share, u.share):.2f}  "
                         f"(help term {auc(u.help_other, s.help_other):.2f})")
    allg = D[D.label.isin(["seen", "unseen"])]
    lines.append(f"  all                 seen {sum(allg.label == 'seen'):2d} unseen {sum(allg.label == 'unseen'):2d}  "
                 f"AUC {auc(allg[allg.label == 'seen'].share, allg[allg.label == 'unseen'].share):.2f}")
    D[["dataset", "label", "kind", "kind_wide", "share", "help_other"]].sort_values(["kind", "label", "share"]).to_csv(
        OUT / "datasets_by_kind.csv", index=False)

    lines += ["", "== 2. M4: seen frequencies vs unseen siblings (share of targets hurt, skip 1)"]
    m4 = D[D.dataset.str.startswith("m4_")][["dataset", "label", "share", "help_other"]].sort_values("share")
    lines += ["  " + l for l in m4.to_string(index=False).splitlines()]
    others = D[D.label.isin(["seen", "unseen"])].groupby("label").share.median()
    lines.append(f"  for comparison, median over all seen / unseen datasets: {others['seen']:.3f} / {others['unseen']:.3f}")

    lines += ["", "== 3. Same-part vs other-part contexts inside composites (pooled rows: one target x seed x run; not independent)"]
    rows, paired = [], []
    for name in PART:
        Y = matched(name, experiments(name))
        Y.to_parquet(OUT / f"experiments_{name}.parquet", index=False)
        for same, g in Y.groupby("same_part"):
            rows.append(dict(dataset=name, label=ALL_DATASETS[name]["label"], context="same part" if same else "other part",
                             experiments=len(g), share_hurt=float((g.delta < 0).mean()), median_delta=float(g.delta.median())))
        # within-target comparison: targets with at least one same-part and one other-part run
        m = Y.groupby(["seed", "target", "same_part"]).delta.mean().unstack("same_part").dropna()
        diff = m[True] - m[False]
        paired.append(dict(dataset=name, label=ALL_DATASETS[name]["label"], targets=len(diff),
                           same_better=float((diff > 0).mean()), median_diff=float(diff.median()),
                           sign_p=float(binomtest(int((diff > 0).sum()), int((diff != 0).sum())).pvalue)))
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "same_vs_other_part.csv", index=False)
    lines += ["  " + l for l in P.round(3).to_string(index=False).splitlines()]
    Q = pd.DataFrame(paired).sort_values("same_better", ascending=False)
    Q.to_csv(OUT / "same_vs_other_part_paired.csv", index=False)
    lines += ["", "== 3b. Within-target: share of targets whose mean Δ is higher with a same-part context (two-sided sign test)"]
    lines += ["  " + l for l in Q.round(3).to_string(index=False).splitlines()]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
