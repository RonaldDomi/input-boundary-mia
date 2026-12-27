"""Analysis of the Chronos-3 study as pre-registered in docs/c3-plan.md (written 2026-12-18 before any result).

Per window, from outputs/c3_released/<model>/<contrast>.parquet (tier 1) and the window tables:
  loss13 = mean per-step loss on Synth's 13 levels; loss9 on 0.1..0.9; S = loss13(chronos-3-large) - loss13(Synth)
  logd = mean log-density; minkpp = mean of the 20% lowest z; mink = mean of the 20% largest step9 losses;
  loss_own, sharp80, cover80, iscore80, inst_rank as stored
Member-ness: for losses lower = member, so AUCs use -score; logd, minkpp higher = member; inst_rank lower = member.

Confirmatory (one-sided, Holm over four):
  T1 Quito   per series d = S - S_bolt (S_bolt = loss9(Bolt) - loss9(Synth)); statistic mean_M(d) - mean_N(d);
             permutation of labels within each match group (one benchmark series + its 4 corpus matches)
  T2 BOOM    per dataset mean S; removed (N) vs siblings (M); permutation over datasets
  T3 twins   per series mean S; AUC M vs N pooled over the source pairs; permutation of labels within each pair;
             placebos: early vs late (both members), H1 vs H2 (both non-members)
  T4 GIFT    per series diff = mean S(M, rdd) - mean S(N); DiD = mean over electricity minus mean over the control
             families (LOOP_SEATTLE, M_DENSE); permutation of family labels between electricity and control series
P1 (outputs/c3_plant_score): per window ref = score(planted) - score(base); AUC dose k vs dose 0, mean of per-dataset
AUCs, for the trace (loss13 ref) and every attack; readout = (AUC - 0.5) / (trace AUC - 0.5).

    uv run python src/c3_analysis.py         -> outputs/c3_analysis/report.txt, tables/*.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import auc, holm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REL, WIN, OUT = ROOT / "outputs" / "c3_released", ROOT / "outputs" / "c3_windows", ROOT / "outputs" / "c3_analysis"
N_PERM = 10_000
MEMBERISH = {"loss13": -1, "loss9": -1, "loss_own": -1, "S": -1, "mink": -1, "iscore80": -1, "sharp80": -1,
             "logd": 1, "minkpp": 1, "cover80": 1, "inst_rank": -1}


def scalar_scores(path):
    t = pq.read_table(path).to_pandas().set_index("wid")
    s9 = np.stack(t.step9.to_numpy()); s13 = np.stack(t.step13.to_numpy()); z = np.stack(t.z.to_numpy())
    k9 = max(1, int(0.2 * s9.shape[1]))
    out = pd.DataFrame({"loss13": s13.mean(1), "loss9": s9.mean(1), "loss_own": t.loss_own,
                        "logd": np.stack(t.logd.to_numpy()).mean(1), "minkpp": np.sort(z, 1)[:, :k9].mean(1),
                        "mink": -np.sort(-s9, 1)[:, :k9].mean(1), "sharp80": t.sharp80, "cover80": t.cover80,
                        "iscore80": t.iscore80, "inst_rank": t.inst_rank}, index=t.index)
    return out


def load_contrast(name, models):
    W = pq.read_table(WIN / f"{name}.parquet", columns=["contrast", "dataset", "unit", "side", "tag", "series", "L", "H"]).to_pandas()
    sc = {m: scalar_scores(REL / m / f"{name}.parquet") for m in models if (REL / m / f"{name}.parquet").exists()}
    return W, sc


def perm_test(values, labels, strata, stat, rng, n=N_PERM):
    """One-sided permutation p of stat(values, labels) (larger = more member), labels shuffled within strata."""
    obs = stat(values, labels)
    idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    null = np.empty(n)
    for b in range(n):
        lab = labels.copy()
        for ix in idx:
            lab[ix] = lab[rng.permutation(ix)]
        null[b] = stat(values, lab)
    return obs, float(((null >= obs - 1e-12).sum() + 1) / (n + 1))


def boot_ci(fn, units, rng, n=2000):
    vals = [fn(rng.choice(units, size=len(units), replace=True)) for _ in range(n)]
    return np.nanpercentile(vals, [2.5, 97.5])


def unit_means(W, s, col):
    d = W[["unit", "side", "dataset", "tag"]].copy(); d["v"] = s[col].reindex(W.index).to_numpy()
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "tables").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    models = sorted(p.name for p in REL.iterdir() if p.is_dir()) if REL.exists() else []
    rep, conf = ["Chronos-3 study (docs/c3-plan.md). Member-ness: AUC > 0.5 = members look more like members.", ""], []

    def S_of(sc, big="c3-large"):
        return sc[big]["loss13"] - sc["c2-synth"]["loss13"]

    # ---- T1 Quito
    if "c3-large" in models:
        W, sc = load_contrast("quito", models)
        W["S"] = S_of(sc).reindex(W.index).to_numpy()
        W["Sb"] = (sc["bolt-base"]["loss9"] - sc["c2-synth"]["loss9"]).reindex(W.index).to_numpy()
        W["grp"] = W.tag
        U = W.groupby(["unit", "side", "grp"]).agg(S=("S", "mean"), Sb=("Sb", "mean")).reset_index()
        U["d"] = U.S - U.Sb
        lab = (U.side == "M").to_numpy().astype(int)
        stat = lambda v, l: float(-(v[l == 1].mean() - v[l == 0].mean()))
        obs, p = perm_test(U.d.to_numpy(), lab, U.grp.to_numpy(), stat, rng)
        a = auc(-U[U.side == "M"].d, -U[U.side == "N"].d); a_raw = auc(-U[U.side == "M"].S, -U[U.side == "N"].S)
        a_b = auc(-U[U.side == "M"].Sb, -U[U.side == "N"].Sb)
        conf.append(("T1 Quito: S gap minus Bolt gap (series)", obs, p))
        rep += ["== T1 Quito (members: corpus series; non-members: QuitoBench series; matched 4:1)",
                f"  series: {int((U.side == 'M').sum())} members, {int((U.side == 'N').sum())} non-members",
                f"  AUC of -S (chronos-3-large vs Synth): {a_raw:.3f};  pre-release control, Bolt vs Synth: {a_b:.3f};  "
                f"difference-in-differences AUC: {a:.3f};  statistic {obs:+.4f}, permutation p {p:.4f}", ""]
        U.to_csv(OUT / "tables" / "t1_quito_units.csv", index=False)

    # ---- T2 BOOM
    if (REL / "c3-large" / "boom.parquet").exists():
        W, sc = load_contrast("boom", models)
        W["S"] = S_of(sc).reindex(W.index).to_numpy()
        D = W[W.tag.isin(["removed", "sibling"])].groupby(["dataset", "side"]).S.mean().reset_index()
        lab = (D.side == "M").to_numpy().astype(int)
        stat = lambda v, l: float(-(v[l == 1].mean() - v[l == 0].mean()))
        obs, p = perm_test(D.S.to_numpy(), lab, np.zeros(len(D)), stat, rng)
        a = auc(-D[D.side == "M"].S, -D[D.side == "N"].S)
        conf.append(("T2 BOOM: S gap (datasets)", obs, p))
        rep += ["== T2 BOOM (members: sibling datasets; non-members: the 15 removed through fev-bench)",
                f"  datasets: {int((D.side == 'M').sum())} members, {int((D.side == 'N').sum())} non-members; AUC {a:.3f}; "
                f"statistic {obs:+.4f}, permutation p {p:.4f}", ""]

    # ---- T3 twins
    if (REL / "c3-large" / "twins.parquet").exists():
        W, sc = load_contrast("twins", models)
        W["S"] = S_of(sc).reindex(W.index).to_numpy()
        pair = {}
        from c3_windows import TWINS
        for m, n in TWINS:
            pair[m] = m; pair[n] = m
        W["pair"] = W.dataset.map(pair)
        U = W.groupby(["unit", "side", "pair", "tag"]).S.mean().reset_index()
        Uu = W.groupby(["unit", "side", "pair"]).S.mean().reset_index()
        lab = (Uu.side == "M").to_numpy().astype(int)
        stat = lambda v, l: auc(-v[l == 1], -v[l == 0])
        obs, p = perm_test(Uu.S.to_numpy(), lab, Uu.pair.to_numpy(), stat, rng, n=2000)
        conf.append(("T3 twins: AUC M vs N (series, within pairs)", obs, p))
        per = [(pr, auc(-g[g.side == "M"].S, -g[g.side == "N"].S), (g.side == "M").sum(), (g.side == "N").sum()) for pr, g in Uu.groupby("pair")]
        plM = auc(-U[(U.side == "M") & (U.tag == "late")].S, -U[(U.side == "M") & (U.tag == "early")].S)
        plN = auc(-U[(U.side == "N") & (U.tag == "H1")].S, -U[(U.side == "N") & (U.tag == "H2")].S)
        rep += ["== T3 time twins (members: Chronos dataset of a listed source; non-members: the same source in 2026)",
                f"  pooled AUC {obs:.3f}, permutation p {p:.4f} (labels shuffled within source pairs)",
                f"  placebos: late vs early, both members {plM:.3f}; H1 vs H2, both non-members {plN:.3f}"]
        rep += [f"    {pr:22s} AUC {a_:.3f}  ({m_} vs {n_} series)" for pr, a_, m_, n_ in per] + [""]

    # ---- T4 GIFT
    if (REL / "c3-large" / "gift.parquet").exists():
        W, sc = load_contrast("gift", models)
        W["S"] = S_of(sc).reindex(W.index).to_numpy()
        G = W[(W.side == "N") | (W.tag == "rdd")]
        P = G.groupby(["dataset", "unit", "side"]).S.mean().unstack("side").dropna()
        P["diff"] = P["M"] - P["N"]
        e = P.loc["electricity", "diff"].to_numpy(); c = pd.concat([P.loc[f, "diff"] for f in ["LOOP_SEATTLE", "M_DENSE"] if f in P.index.get_level_values(0)]).to_numpy()
        vals = np.r_[e, c]; lab = np.r_[np.ones(len(e)), np.zeros(len(c))].astype(int)
        stat = lambda v, l: float(-(v[l == 1].mean() - v[l == 0].mean()))
        obs, p = perm_test(vals, lab, np.zeros(len(vals)), stat, rng)
        conf.append(("T4 GIFT electricity: within-series S difference minus controls", obs, p))
        fams = {f: (float(P.loc[f, "diff"].mean()), float((P.loc[f, "diff"] < 0).mean()), len(P.loc[f])) for f in P.index.get_level_values(0).unique()}
        rep += ["== T4 GIFT split (within series: member windows before the train-split end minus test-portion windows)",
                f"  DiD electricity vs controls {obs:+.4f}, permutation p {p:.4f}"]
        rep += [f"    {f:18s} mean diff {m_:+.4f}, share of series with member lower {s_:.2f} ({n_} series)" for f, (m_, s_, n_) in fams.items()] + [""]

    if conf:
        adj = holm([c_[2] for c_ in conf])
        rep += ["== Confirmatory, Holm over the tests run"] + [f"  {n:66s} stat {o:+.4f}  p {p:.4f}  Holm {h:.4f}" for (n, o, p), h in zip(conf, adj)] + [""]

    # ---- secondary: every score and size, AUC at the unit level per contrast
    rows = []
    for name in ["quito", "boom", "twins", "gift", "h4"]:
        if not (WIN / f"{name}.parquet").exists():
            continue
        W, sc = load_contrast(name, models)
        if name == "gift":
            W = W[(W.side == "N") | (W.tag == "rdd")]
        if name == "boom":
            W = W[W.tag.isin(["removed", "sibling"])]
        unit = "dataset" if name in ("boom", "h4") else "unit"
        for m, s in sc.items():
            for col, sign in MEMBERISH.items():
                if col == "S" or col not in s:
                    continue
                d = W[[unit, "side"]].copy(); d["v"] = sign * s[col].reindex(W.index).to_numpy()
                U = d.groupby([unit, "side"]).v.mean().reset_index()
                rows.append(dict(contrast=name, model=m, score=col, auc=auc(U[U.side == "M"].v.dropna(), U[U.side == "N"].v.dropna()),
                                 n_m=int((U.side == "M").sum()), n_n=int((U.side == "N").sum())))
    if rows:
        T = pd.DataFrame(rows); T.to_csv(OUT / "tables" / "secondary_auc.csv", index=False)
        piv = T[T.score.isin(["loss13", "loss9", "logd", "minkpp", "inst_rank"])].pivot_table(index=["contrast", "score"], columns="model", values="auc")
        rep += ["== Secondary: unit-level AUC per contrast, score and model (raw scores, no reference)"] + ["  " + l for l in piv.round(3).to_string().splitlines()] + [""]

    # ---- P1 planted
    PS = ROOT / "outputs" / "c3_plant_score"
    if (PS / "c3-mini-planted" / "windows.parquet").exists():
        W = pq.read_table(ROOT / "outputs" / "c3_plant" / "windows.parquet", columns=["dataset", "unit", "side", "tag", "dose"]).to_pandas()
        b, pl = scalar_scores(PS / "c3-mini-base" / "windows.parquet"), scalar_scores(PS / "c3-mini-planted" / "windows.parquet")
        R = W.join((pl - b).add_suffix("_ref")).join(pl).join(b.add_suffix("_base"))
        t2 = {}
        for m in ["c3-mini-base", "c3-mini-planted"]:
            f = PS / m / "windows_t2.parquet"
            if f.exists():
                t = pq.read_table(f).to_pandas().set_index("wid")
                t2[m] = pd.DataFrame({"ctx": np.stack(t.ctx).mean(1), "edit": np.stack(t.edit).mean(1), "roll": t.roll}, index=t.index)
        if len(t2) == 2:
            R = R.join(t2["c3-mini-planted"].add_suffix("_pl")).join((t2["c3-mini-planted"] - t2["c3-mini-base"]).add_suffix("_ref2"))
        cols = [("trace: loss13 planted - base", "loss13_ref", -1), ("loss13 planted alone", "loss13", -1),
                ("logd planted - base", "logd_ref", 1), ("Min-K%++ planted - base", "minkpp_ref", 1),
                ("inst_rank planted alone", "inst_rank", -1), ("base model alone (control)", "loss13_base", -1),
                ("CoDeC ctx delta planted", "ctx_pl", 1), ("ctx delta planted - base", "ctx_ref2", 1),
                ("input edits planted - base", "edit_ref2", 1)]
        rep += ["== P1 planted Chronos-3-mini: AUC dose k vs held-out (mean of per-dataset AUCs)"]
        rep.append("  dose  " + "".join(f"{n[:22]:>24s}" for n, _, _ in cols))
        prow = []
        for k in sorted(d for d in W.dose.unique() if d > 0):
            vals = []
            for n, c, sgn in cols:
                if c not in R:
                    vals.append(np.nan); continue
                per = [auc(sgn * g[g.dose == k][c].dropna(), sgn * g[g.dose == 0][c].dropna()) for _, g in R.groupby("dataset")
                       if (g.dose == k)[g[c].notna()].sum() >= 10 and (g.dose == 0)[g[c].notna()].sum() >= 10]
                vals.append(np.mean(per) if per else np.nan); prow.append(dict(dose=k, score=n, auc=vals[-1], n_datasets=len(per)))
            rep.append(f"  {k:4d}  " + "".join(f"{v:24.3f}" for v in vals))
        pd.DataFrame(prow).to_csv(OUT / "tables" / "p1_auc.csv", index=False)
        rep.append("")
    (OUT / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
