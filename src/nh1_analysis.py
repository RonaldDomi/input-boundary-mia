"""NH1 analysis (docs/nohist-plan.md), written before the NH1 scores were looked at. Reads outputs/ only.

Per target: Δ_c = mean log-prob of the 64 target values with context c − without (S3: the no-context row of the
same run), averaged over the 5 runs. Per dataset (averaged over target seeds 0 and 1): the share score (share of
targets with Δ_same < 0), mean Δ per condition, and the help terms (mean over targets of Δ_same − Δ_other and
Δ_same − Δ_noise). Labels: Chronos-T5 (ts_data catalogues). Cousins are left out.

    uv run python src/nh1_analysis.py           # Chronos-T5-small -> outputs/nh1_analysis/report.txt, dataset_scores.csv
    uv run python src/nh1_analysis.py large     # Chronos-T5-large -> report_large.txt, dataset_scores_large.csv
    uv run python src/nh1_analysis.py e4        # E4 checkpoints   -> report_e4.txt (H-E4: exact test over 924 splits)
    uv run python src/nh1_analysis.py small 1   # the same without the first target value (post hoc) -> report_skip1.txt
"""

import itertools

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RES = OUT / "nh1_analysis"
VERSIONS = {"s1": "target scale", "s2": "dataset scale", "s3": "context-sample scale", "s4": "history 10"}
EXTRA = {"s5": "independent scales"}   # added 2026-11-09, reported on its own (not in the Holm family of S1-S4)
FLAGGED = {"nn5_daily", "ett1", "ett2", "saugeenday"}       # 30-99 target datapoints
N_PERM = 20000


def target_deltas(path, skip=0, max_clip=None):
    t = pq.read_table(path).to_pandas()
    t["lp"] = t.logprobs.map(lambda v: float(np.mean(np.asarray(v)[skip:])))
    if max_clip is not None:
        bad = set(t.loc[t.target_clipped > max_clip, "target"])
        t = t[~t.target.isin(bad)]
    none = t[t.condition == "none"]
    ctx = t[t.condition != "none"]
    if (none.run >= 0).any():                                   # S3: no-context row per run
        base = none.set_index(["target", "run"]).lp
        ctx = ctx.assign(delta=ctx.lp.to_numpy() - base.reindex(list(zip(ctx.target, ctx.run))).to_numpy())
    else:
        base = none.set_index("target").lp
        ctx = ctx.assign(delta=ctx.lp.to_numpy() - base.reindex(ctx.target).to_numpy())
    return ctx.groupby(["target", "condition"]).delta.mean().unstack("condition"), t


def dataset_scores(version, skip=0, max_clip=None, run="small", tag="chronos-t5-small"):
    rows = []
    base = OUT / f"nh1_{run}_{version}" / tag
    for seed_dir in sorted(base.glob("seed*")):
        for p in sorted((seed_dir / "logprobs").glob("*.parquet")):
            d, t = target_deltas(p, skip, max_clip)
            if len(d) == 0:
                continue
            rows.append(dict(dataset=p.stem, seed=seed_dir.name, n=len(d),
                             share=float((d["same"] < 0).mean()), helps=float((d["same"] > 0).mean()),
                             help_other=float((d["same"] - d["other"]).mean()),
                             help_noise=float((d["same"] - d["noise"]).mean()),
                             **{f"d_{c}": float(d[c].mean()) for c in ["same", "other", "noise", "shuffled"]},
                             target_clipped=float(t.target_clipped.mean()), ctx_clipped=float(
                                 t.loc[t.condition == "same", "ctx_clipped"].mean())))
    D = pd.DataFrame(rows).groupby("dataset", as_index=False).mean(numeric_only=True)
    D["label"] = D.dataset.map(lambda n: ALL_DATASETS[n]["label"])
    return D


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def perm_p(hi, lo, rng):
    """One-sided p for AUC(hi > lo) by permutation of the labels."""
    x = np.r_[hi, lo]
    obs = auc(hi, lo)
    n = len(hi)
    null = np.array([auc(*np.split(x[rng.permutation(len(x))], [n])) for _ in range(N_PERM)])
    return obs, float(((null >= obs - 1e-12).sum() + 1) / (N_PERM + 1))


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main(run="small", skip=0):
    tag = {"small": "chronos-t5-small", "large": "chronos-t5-large"}[run]
    suffix = ("" if run == "small" else f"_{run}") + (f"_skip{skip}" if skip else "")
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rep, help_res, share_res, all_D = [], [], [], []
    extra = {v: w for v, w in EXTRA.items() if (OUT / f"nh1_{run}_{v}" / tag).exists()}
    for v, what in {**VERSIONS, **extra}.items():
        D = dataset_scores(v, skip=skip, run=run, tag=tag)
        D["version"] = v
        all_D.append(D)
        s, u = D[D.label == "seen"], D[D.label == "unseen"]
        a_h, p_h = perm_p(u.help_other, s.help_other, rng)       # CoDeC: the help is larger on unseen data
        a_n, p_n = perm_p(u.help_noise, s.help_noise, rng)
        a_s, p_s = perm_p(s.share, u.share, rng)                 # share score: seen higher
        help_res.append((v, a_h, p_h, a_n, p_n)); share_res.append((v, a_s, p_s))
    nv = len(VERSIONS)
    h_adj = list(holm([r[2] for r in help_res[:nv]])) + [np.nan] * (len(help_res) - nv)
    s_adj = list(holm([r[2] for r in share_res[:nv]])) + [np.nan] * (len(share_res) - nv)
    names = {**VERSIONS, **EXTRA}
    rep.append(f"NH1 (docs/nohist-plan.md), {tag}, 39 datasets (seen 16, unseen 20, cousins 3 left out)"
               + (f"; first {skip} target value(s) left out (post hoc, not pre-registered)" if skip else ""))
    rep.append("\n== Primary: help term AUC(unseen > seen) of mean(Δ_same − Δ_other); Holm across versions")
    for (v, a_h, p_h, a_n, p_n), adj in zip(help_res, h_adj):
        rep.append(f"  {v} {names[v]:22s} AUC {a_h:.2f}  p {p_h:.4f}  Holm {adj:.4f}   (same − noise: AUC {a_n:.2f}, p {p_n:.4f})")
    rep.append("\n== Secondary: share score AUC(seen > unseen); Holm across versions")
    for (v, a_s, p_s), adj in zip(share_res, s_adj):
        rep.append(f"  {v} {names[v]:22s} AUC {a_s:.2f}  p {p_s:.4f}  Holm {adj:.4f}")
    D = pd.concat(all_D)
    D.to_csv(RES / f"dataset_scores{suffix}.csv", index=False)
    rep.append("\n== Descriptive: medians over datasets (seen / unseen)")
    cols = ["d_same", "d_other", "d_noise", "d_shuffled", "help_other", "help_noise", "share", "helps",
            "target_clipped", "ctx_clipped"]
    rows = []
    for v in {**VERSIONS, **extra}:
        g = D[D.version == v]
        for lab in ["seen", "unseen"]:
            h = g[g.label == lab]
            rows.append(dict(version=v, label=lab, n=len(h), **{c: round(float(h[c].median()), 3) for c in cols}))
    rep.append(pd.DataFrame(rows).to_string(index=False))
    rep.append("  d_* = mean Δ (log-prob with context − without; > 0 = the context helped); helps = share of targets "
               "with Δ_same > 0")
    rep.append("\n== Unseen datasets where same-dataset context helps on average (d_same > 0)")
    for v in {**VERSIONS, **extra}:
        u = D[(D.version == v) & (D.label == "unseen")]
        s = D[(D.version == v) & (D.label == "seen")]
        rep.append(f"  {v}: unseen {int((u.d_same > 0).sum())}/{len(u)}, seen {int((s.d_same > 0).sum())}/{len(s)}")
    rep.append("\n== Sensitivity (descriptive): AUCs without the 30–99 datasets / skip-10 / targets with >20% clipped values out")
    for v in {**VERSIONS, **extra}:
        parts = []
        for label, Dx in [("main", D[D.version == v]),
                        ("no-flagged", D[(D.version == v) & ~D.dataset.isin(FLAGGED)]),
                        ("skip10", dataset_scores(v, skip=10, run=run, tag=tag).assign(version=v)),
                        ("clip<=20%", dataset_scores(v, skip=skip, max_clip=0.2, run=run, tag=tag).assign(version=v))]:
            s, u = Dx[Dx.label == "seen"], Dx[Dx.label == "unseen"]
            parts.append(f"{label}: help {auc(u.help_other, s.help_other):.2f} share {auc(s.share, u.share):.2f}")
        rep.append(f"  {v}: " + " | ".join(parts))
    (RES / f"report{suffix}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


GROUP_A = ["covid_deaths", "dominick", "fred_md", "nn5_daily", "restaurant", "traffic"]           # m3_monthly: no datapoints
GROUP_B = ["bitbrains_fast_storage", "bitbrains_rnd", "loop_seattle", "m5", "sz_taxi", "tourism_monthly"]   # hierarchical_sales: none


def e4():
    """H-E4: D(d) = score(checkpoint trained on d's group) − score(the other checkpoint); exact two-sided test over all
    C(12,6) = 924 ways to call 6 of the 12 datasets group A (as E4)."""
    RES.mkdir(parents=True, exist_ok=True)
    rep = ["NH1 on E4 (Chronos-T5-small fine-tuned on group A or B, 16k steps), 12 group datasets (6 + 6); "
           "D = trained checkpoint − other checkpoint, exact two-sided test over 924 splits"]
    ds = GROUP_A + GROUP_B
    signs_obs = np.array([1.0] * 6 + [-1.0] * 6)
    splits = [np.array([1.0 if k in S else -1.0 for k in range(12)]) for S in itertools.combinations(range(12), 6)]
    res = {}
    for v in VERSIONS:
        sc = {t: dataset_scores(v, run="e4", tag=t).set_index("dataset")
              for t in ["chronos-t5-small", "group_a_step-16000", "group_b_step-16000"]}
        line = []
        for m in ["help_other", "help_noise", "share", "d_same"]:
            x = (sc["group_a_step-16000"].loc[ds, m] - sc["group_b_step-16000"].loc[ds, m]).to_numpy()
            obs = float((signs_obs * x).mean())
            null = np.array([float((s * x).mean()) for s in splits])
            p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
            res.setdefault(m, []).append((v, obs, p))
            line.append(f"{m} {obs:+.3f} (p {p:.4f})")
        base = sc["chronos-t5-small"]
        drift = {lab: round(float((sc["group_a_step-16000"].loc[g, "d_same"] - base.loc[g, "d_same"]).mean()), 3)
                 for lab, g in [("A-trained", GROUP_A), ("B-control", GROUP_B)]}
        rep.append(f"  {v} {VERSIONS[v]:22s} " + " | ".join(line) + f"   [checkpoint A vs base, mean Δ_same change: {drift}]")
    rep.append("\n== Holm across the 4 versions (pre-registered: help term and share score)")
    for m in ["help_other", "share"]:
        adj = holm([p for _, _, p in res[m]])
        rep.append(f"  {m}: " + ", ".join(f"{v} {a:.4f}" for (v, _, _), a in zip(res[m], adj)))
    (RES / "report_e4.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "small"
    e4() if arg == "e4" else main(arg, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
