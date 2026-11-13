"""NH2 analysis (docs/nohist-plan.md, section NH2), written 2026-11-12 before any NH2 score. Reads outputs/ only (plus
the series for the persistence measure).

Per target: Δ_c = mean log-prob of the target values (first value left out unless stated) with context c − without,
averaged over the 5 seeds. Per dataset: share score = share of targets with Δ_same < 0; median Δ_same; help term =
mean(Δ_same − Δ_other); loss baseline = mean no-context log-prob. Contexts: global (`same`, primary) or matched
(`same_part` where the dataset has parts, else global).

    uv run python src/nh2_analysis.py main   -> outputs/nh2_analysis/report_main.txt, dataset_scores.csv
    uv run python src/nh2_analysis.py main large   (or mini, base) -> report_main_large.txt, dataset_scores_large.csv
    uv run python src/nh2_analysis.py e4     -> outputs/nh2_analysis/report_e4.txt
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "nh2_analysis"
N_PERM, SEED = 100_000, 0
COMPOSITE = {"m4_hourly", "m4_daily", "m4_weekly", "m4_monthly", "m4_quarterly", "m4_yearly", "kdd_cup_2018",
             "weather", "fred_md", "tourism_monthly"}        # rule of src/nh1_composite_analysis.py
ADDED = ["electricity_15min", "ushcn_daily", "london_smart_meters", "wiki_daily_100k", "favorita_sales", "pems08",
         "boom_hourly"]
TWINS = {"wiki_pageviews_2026": "wiki_daily_100k", "nyc_taxi_2026": "taxi_1h", "ecobici_2026": "mexico_city_bikes",
         "era5_2026": None}
GROUP_A = ["covid_deaths", "dominick", "fred_md", "nn5_daily", "restaurant", "traffic"]
GROUP_B = ["bitbrains_fast_storage", "bitbrains_rnd", "loop_seattle", "m5", "sz_taxi", "tourism_monthly"]


def family_of():
    sys.path.insert(0, str(ROOT / "jobs"))
    from make_nh2_configs import FAMILY
    return FAMILY


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def perm_p(hi, lo, rng, n=N_PERM):
    """AUC(hi > lo) and its one-sided label-permutation p-value."""
    x, k = np.r_[hi, lo].astype(float), len(hi)
    obs = auc(hi, lo)
    ranks = pd.Series(x).rank().to_numpy()                      # AUC from rank sums (ties: average ranks)
    null = np.empty(n)
    for b in range(n):
        r = ranks[rng.permutation(len(x))[:k]]
        null[b] = (r.sum() - k * (k + 1) / 2) / (k * (len(x) - k))
    return obs, float(((null >= obs - 1e-12).sum() + 1) / (n + 1))


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def target_table(path, skip):
    """Per target: seed-averaged Δ per condition, Δ_same without own-series contexts, no-context log-prob, part."""
    t = pq.read_table(path).to_pandas()
    t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[skip:])))
    none = t[t.condition == "none"].set_index("target")
    ctx = t[t.condition != "none"].copy()
    ctx["delta"] = ctx.lp.to_numpy() - none.lp.reindex(ctx.target).to_numpy()
    T = ctx.groupby(["target", "condition"]).delta.mean().unstack("condition")
    own = ctx[(ctx.condition == "same") & (ctx.ctx_same_series == 0)].groupby("target").delta.mean()
    T["same_no_own"] = own.reindex(T.index)
    T["base_lp"] = none.lp.reindex(T.index)
    T["part"] = none.target_part.reindex(T.index) if "target_part" in none else ""
    T["matched"] = T["same_part"] if "same_part" in T else T["same"]
    T["fallback_share"] = (ctx[ctx.condition == "same_part"].groupby("target").matched_fallback.mean()
                           .reindex(T.index) if "same_part" in T else 0.0)
    return T


def dataset_row(name, T):
    return dict(dataset=name, label=ALL_DATASETS[name]["label"], n=len(T),
                share=float((T["same"] < 0).mean()), share_matched=float((T["matched"] < 0).mean()),
                share_no_own=float((T["same_no_own"].dropna() < 0).mean()),
                median_d=float(T["same"].median()), mean_d=float(T["same"].mean()), help_other=float((T["same"] - T["other"]).mean()),
                base_lp=float(T["base_lp"].mean()), fallback=float(np.nanmean(T["fallback_share"])))


def scores(run_dir, tag, skip):
    rows, tables = [], {}
    for p in sorted((run_dir / tag / "seed2" / "logprobs").glob("*.parquet")):
        T = target_table(p, skip)
        tables[p.stem] = T
        rows.append(dataset_row(p.stem, T))
    return pd.DataFrame(rows), tables


def persistence(name, run_dir, tag):
    """Median lag-1 autocorrelation of the targets (values / own scale), or NaN if the series cannot be loaded."""
    try:
        import measure_nohist as M
        S = M.trained_series(name)
        tg = pq.read_table(run_dir / tag / "seed2" / "targets" / f"{name}.parquet").to_pandas()
        r = [np.corrcoef(y[:-1], y[1:])[0, 1] for y in
             (S[j][s: s + 64] for j, s in zip(tg.pool_index, tg.start)) if np.std(y) > 0]
        return float(np.nanmedian(r))
    except Exception as e:                                      # e.g. only a sample of a local dataset on this machine
        print(f"  persistence {name}: {type(e).__name__}", flush=True)
        return float("nan")


def seen_unseen(D, col):
    return D[D.label == "seen"][col], D[D.label == "unseen"][col]


def main(size="small"):
    RES.mkdir(parents=True, exist_ok=True)
    run_dir, tag = ROOT / "outputs" / f"nh2_{size}_s5", f"chronos-t5-{size}"
    sfx = "" if size == "small" else f"_{size}"
    rng = np.random.default_rng(SEED)
    D, tables = scores(run_dir, tag, 1)
    A = D[D.label.isin(["seen", "unseen"]) & (D.n >= 30)]           # a dataset needs at least 30 targets
    rep = [f"NH2 main run, Chronos-T5-{size}, S5, first value left out; {int((A.label == 'seen').sum())} seen vs "
           f"{int((A.label == 'unseen').sum())} unseen named datasets; targets per dataset {int(D.n.min())}–{int(D.n.max())}"]

    a, p = perm_p(*seen_unseen(A, "share"), rng)
    rep += ["", "== Primary (H-NH2): share score, global contexts, AUC(seen > unseen), one-sided permutation",
            f"  AUC {a:.3f}  p {p:.5f}  ({N_PERM:,} permutations)"]

    fam = family_of()
    U = A[~A.dataset.isin(COMPOSITE)]
    F = A.assign(family=A.dataset.map(lambda d: fam.get(d, d)))
    mixed = F.groupby("family").label.nunique()
    assert (mixed == 1).all(), f"families with mixed labels: {list(mixed[mixed > 1].index)}"
    F = F.groupby("family").agg(label=("label", "first"), share=("share", "mean")).reset_index()
    checks = [("uniform datasets only", *perm_p(*seen_unseen(U, "share"), rng), f"{(U.label == 'seen').sum()} vs {(U.label == 'unseen').sum()}"),
              ("one score per source family", *perm_p(*seen_unseen(F, "share"), rng), f"{(F.label == 'seen').sum()} vs {(F.label == 'unseen').sum()}"),
              ("without own-series contexts", *perm_p(*seen_unseen(A.dropna(subset=["share_no_own"]), "share_no_own"), rng),
               f"single-series datasets drop out: {sorted(A[A.share_no_own.isna()].dataset)}")]
    adj = holm([c[2] for c in checks])
    rep += ["", "== Confound checks (Holm within the family of 3)"]
    rep += [f"  {n:30s} AUC {a:.3f}  p {p:.5f}  Holm {h:.5f}  {k}" for (n, a, p, k), h in zip(checks, adj)]

    rep += ["", "== Secondary and descriptive (exploratory, unadjusted)"]
    sec = [("matched contexts where available (B)", seen_unseen(A, "share_matched"), True),
           ("median Δ_same (continuous; seen lower)", seen_unseen(A, "median_d")[::-1], True),
           ("help term (unseen higher)", seen_unseen(A, "help_other")[::-1], True),
           ("loss baseline: no-context log-prob (seen higher)", seen_unseen(A, "base_lp"), True),
           ("without datasets with < 100 targets", seen_unseen(A[A.n >= 100], "share"), True),
           ("the 7 added datasets only", seen_unseen(A[A.dataset.isin(ADDED)], "share"), True)]
    for skip in [0, 10]:
        Dk, _ = scores(run_dir, tag, skip)
        sec.append((f"first {skip} values left out" if skip else "all 64 values",
                    seen_unseen(Dk[Dk.label.isin(['seen', 'unseen'])], "share"), True))
    for n, (hi, lo), _ in sec:
        a, p = perm_p(hi, lo, rng, 20_000)
        rep.append(f"  {n:48s} AUC {a:.3f}  p {p:.4f}  ({len(hi)} vs {len(lo)})")

    boot = []                                                   # bootstrap over targets within each dataset
    brng = np.random.default_rng(1)
    for _ in range(1000):
        sh = {d: float((T["same"].to_numpy()[brng.integers(0, len(T), len(T))] < 0).mean())
              for d, T in tables.items() if d in set(A.dataset)}
        boot.append(auc([sh[d] for d in A[A.label == "seen"].dataset], [sh[d] for d in A[A.label == "unseen"].dataset]))
    rep.append(f"  bootstrap over targets: primary AUC 95% interval {np.percentile(boot, 2.5):.3f}–{np.percentile(boot, 97.5):.3f}")

    rep += ["", "== Composites: global vs matched share per dataset (and fallback share of matched rows)"]
    C = D[D.fallback < 1]                                        # datasets with parts (others always fall back)
    rep += ["  " + l for l in C[["dataset", "label", "n", "share", "share_matched", "fallback"]].round(3)
            .to_string(index=False).splitlines()]
    parts = []
    for d in C.dataset:
        T = tables[d]
        for part, g in T.groupby("part"):
            parts.append(dict(dataset=d, part=part, n=len(g), share=float((g["same"] < 0).mean()),
                              share_matched=float((g["matched"] < 0).mean())))
    pd.DataFrame(parts).to_csv(RES / f"part_scores{sfx}.csv", index=False)

    rep += ["", "== M4: seen frequencies vs unseen siblings"]
    rep += ["  " + l for l in D[D.dataset.str.startswith("m4_")][["dataset", "label", "n", "share", "share_matched"]]
            .sort_values("share").round(3).to_string(index=False).splitlines()]
    rep += ["", "== Twins (2026 data of seen sources) next to their sources"]
    for t, s in TWINS.items():
        if t in set(D.dataset):
            a = D.set_index("dataset")
            rep.append(f"  {t:22s} share {a.loc[t, 'share']:.3f}" + (f"   source {s}: {a.loc[s, 'share']:.3f}" if s else ""))
    D["persistence"] = [persistence(d, run_dir, tag) for d in D.dataset]
    ok = A.merge(D[["dataset", "persistence"]], on="dataset").dropna(subset=["persistence"])
    rep += ["", f"== Share vs persistence (lag-1 autocorrelation of targets), Spearman over {len(ok)} datasets: "
            f"{ok.share.corr(ok.persistence, method='spearman'):.2f}"]
    D.to_csv(RES / f"dataset_scores{sfx}.csv", index=False)
    (RES / f"report_main{sfx}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


def e4():
    RES.mkdir(parents=True, exist_ok=True)
    run_dir = ROOT / "outputs" / "nh2_e4_s5"
    tags = {"base": "chronos-t5-small", "A": "group_a_step-16000", "B": "group_b_step-16000"}
    sc = {k: scores(run_dir, t, 1)[0].set_index("dataset") for k, t in tags.items()}
    ds = GROUP_A + GROUP_B
    signs = np.array([1.0] * 6 + [-1.0] * 6)
    splits = [np.array([1.0 if k in S else -1.0 for k in range(12)]) for S in itertools.combinations(range(12), 6)]
    rep = ["NH2 E4 (Chronos-T5-small fine-tuned on group A or B, 16k steps), S5, first value left out, 12 group "
           "datasets; x = score(A copy) − score(B copy), + for group A, − for group B; exact one-sided test, 924 splits",
           "", "== Co-primary (H-E4-S5), Holm over the two"]
    res = []
    for m, name, sign in [("share", "share score (trained copy higher)", 1.0),
                          ("mean_d", "mean Δ_same (trained copy lower)", -1.0)]:
        x = sign * (sc["A"].loc[ds, m] - sc["B"].loc[ds, m]).to_numpy()
        obs = float((signs * x).mean())
        null = np.array([float((s * x).mean()) for s in splits])
        res.append((name, obs, float((null >= obs - 1e-12).mean())))
    for (name, obs, p), h in zip(res, holm([r[2] for r in res])):
        rep.append(f"  {name:38s} effect {obs:+.4f}  p {p:.4f}  Holm {h:.4f}")
    rep += ["", "== Per dataset: share score of base / A copy / B copy"]
    T = pd.DataFrame({k: sc[k].loc[ds, "share"] for k in tags}).assign(group=["A"] * 6 + ["B"] * 6)
    rep += ["  " + l for l in T.round(3).to_string().splitlines()]
    (RES / "report_e4.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


def e4_doses():
    """E4 dose-response: the H-E4-S5 test at 250, 1,000, 4,000 steps (outputs/nh2_e4_doses_s5) and 16,000 steps
    (outputs/nh2_e4_s5); Holm over the 3 new doses x 2 scores. Pre-registered 2026-11-13 (docs/nohist-plan.md)."""
    RES.mkdir(parents=True, exist_ok=True)
    ds = GROUP_A + GROUP_B
    signs = np.array([1.0] * 6 + [-1.0] * 6)
    splits = [np.array([1.0 if k in S else -1.0 for k in range(12)]) for S in itertools.combinations(range(12), 6)]
    base = scores(ROOT / "outputs" / "nh2_e4_s5", "chronos-t5-small", 1)[0].set_index("dataset")
    rep = ["NH2 E4 dose-response: x = score(A copy) − score(B copy), + for group A, − for group B, mean over 12 group "
           "datasets; exact one-sided test over 924 splits; Holm over the 3 new doses x 2 scores", ""]
    res, table = [], []
    for steps in [250, 1000, 4000, 16000]:
        run = ROOT / "outputs" / ("nh2_e4_s5" if steps == 16000 else "nh2_e4_doses_s5")
        sc = {g: scores(run, f"group_{g.lower()}_step-{steps}", 1)[0].set_index("dataset") for g in "AB"}
        for m, name, sign in [("share", "share score", 1.0), ("mean_d", "mean Δ_same", -1.0)]:
            x = sign * (sc["A"].loc[ds, m] - sc["B"].loc[ds, m]).to_numpy()
            obs = float((signs * x).mean())
            p = float((np.array([float((s * x).mean()) for s in splits]) >= obs - 1e-12).mean())
            res.append((steps, name, obs, p))
        for g, grp in [("A", GROUP_A), ("B", GROUP_B)]:
            own = float((sc[g].loc[grp, "share"] - base.loc[grp, "share"]).mean())
            other = float((sc[g].loc[[d for d in ds if d not in grp], "share"] - base.loc[[d for d in ds if d not in grp], "share"]).mean())
            table.append(dict(steps=steps, copy=g, own_group_change=own, other_group_change=other))
    new = [i for i, r in enumerate(res) if r[0] != 16000]
    adj = dict(zip(new, holm([res[i][3] for i in new])))
    for i, (steps, name, obs, p) in enumerate(res):
        rep.append(f"  {steps:6d} steps  {name:12s} effect {obs:+.4f}  p {p:.4f}" + (f"  Holm {adj[i]:.4f}" if i in adj else "  (reported before)"))
    rep += ["", "== Change of the share score vs the original model, own group vs the other group (mean over 6 datasets)"]
    rep += ["  " + l for l in pd.DataFrame(table).round(3).to_string(index=False).splitlines()]
    (RES / "report_e4_doses.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    args = sys.argv[1:] or ["main"]
    if args[0] == "e4":
        e4()
    elif args[0] == "e4_doses":
        e4_doses()
    else:
        main(args[1] if len(args) > 1 else "small")
