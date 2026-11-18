"""ReCaLL / Con-ReCall from the prefix runs (src/measure_prefix.py), next to CoDeC's share score (NH2) and the
target alone (src/measure_alone.py), on the same targets (the kept ones).

Per target (first value left out, as NH2's primary; the 63 scored values), LL = mean log-prob of its values:
  LL0      alone (nothing in front)        LLnm  with the non-member prefix     LLm  with the member prefix
  recall      LLnm / LL0 (ReCaLL, Xie et al. 2024): > 1 = the non-member prefix makes the target less likely;
              members are expected higher
  mprefix     LLm / LL0 (the same with the member prefix; the paper reports it near chance)
  conrecall_g (LLnm - g * LLm) / LL0 (Con-ReCall, Wang et al. 2025, in log-likelihood form), g = 1 and 0.5
Each score is computed per prefix set and shape, then averaged over the 5 sets (the main number); the spread over
the 5 sets is reported too. Per dataset: the mean over its kept targets. AUC(seen > unseen) over the named
seen/unseen datasets with at least 30 kept targets, one-sided permutation p; CoDeC's share on the same datasets.
Versions: all datasets; only datasets whose non-member prefix is not "matched" (faithful ReCaLL).
Four cells (ReCaLL's Figure 5 for our data): mean change per value LLx - LL0 and the share of targets hurt
(LLx < LL0), for seen / unseen targets with member / non-member prefixes.
Twin test: per old / 2026 pair with the same non-member prefix, AUC over targets (old > 2026) of recall and of LL0
(LL0 checks a time shift: if the target alone already separates the two, the difference is not membership).

    uv run python src/prefix_analysis.py <mini|small|base|large>   -> outputs/prefix_analysis/
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import N_PERM, SEED, auc, perm_p, scores  # noqa: E402
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "prefix_analysis"
SKIP = 1
MAP = json.loads((ROOT / "jobs" / "recall_map.json").read_text())["map"]
TWINS = [("wiki_daily_100k", "wiki_pageviews_2026"), ("taxi_1h", "nyc_taxi_2026"),
         ("mexico_city_bikes", "ecobici_2026")]
SCORES = ["recall", "mprefix", "conrecall_1", "conrecall_0.5"]


def mean_ll(col):
    return np.array([float(np.mean(v[SKIP:])) for v in col])


def target_table(size, name):
    """One row per kept target, prefix set and shape: LL0, LLnm, LLm."""
    tag = f"chronos-t5-{size}"
    lp = pd.read_parquet(ROOT / "outputs" / f"prefix_{size}" / tag / "seed2" / "logprobs" / f"{name}.parquet")
    lp["ll"] = mean_ll(lp["logprobs"])
    w = lp.pivot_table(index=["target", "set", "shape"], columns="side", values="ll").reset_index()
    a = pd.read_parquet(ROOT / "outputs" / f"alone_{size}" / tag / "seed2" / "logprobs" / f"{name}.parquet",
                        columns=["target", "logprobs"])
    a["ll0"] = mean_ll(a["logprobs"])
    w = w.merge(a[["target", "ll0"]], on="target")
    w["recall"] = w["nm"] / w["ll0"]
    w["mprefix"] = w["m"] / w["ll0"]
    for g in (1, 0.5):
        w[f"conrecall_{g:g}"] = (w["nm"] - g * w["m"]) / w["ll0"]
    return w


def auc_table(D, cols, rng):
    A = D[D.label.isin(["seen", "unseen"]) & (D.n >= 30)]
    s, u = A[A.label == "seen"], A[A.label == "unseen"]
    return {c: perm_p(s[c], u[c], rng) for c in cols}, len(s), len(u)


def main(size):
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tag = f"chronos-t5-{size}"
    share = scores(ROOT / "outputs" / f"nh2_{size}_s5", tag, SKIP)[0].set_index("dataset")["share"]
    rows, cells, per_set, twin_t = [], [], [], {}
    for name in MAP:
        W = target_table(size, name)
        lab = ALL_DATASETS[name]["label"]
        for shape, g in W.groupby("shape"):
            t = g.groupby("target")[SCORES].mean()
            rows.append(dict(dataset=name, label=lab, shape=shape, n=len(t), nm_kind=MAP[name]["nm"]["kind"],
                             m_kind=MAP[name]["m"]["kind"], share=share.get(name, np.nan), **t.mean().to_dict()))
            for k, gs in g.groupby("set"):
                per_set.append(dict(dataset=name, label=lab, shape=shape, set=k, n=len(gs),
                                    nm_kind=MAP[name]["nm"]["kind"], **gs[SCORES].mean().to_dict()))
            for side, cell in (("nm", "NM"), ("m", "M")):
                d = g[side] - g["ll0"]
                cells.append(dict(dataset=name, label=lab, shape=shape, prefix=cell, change=d.mean(),
                                  hurt=(d < 0).mean()))
            if name in {x for p in TWINS for x in p}:
                twin_t[name, shape] = g.groupby("target")[["recall", "ll0"]].mean()
    D, PS, C = pd.DataFrame(rows), pd.DataFrame(per_set), pd.DataFrame(cells)
    D.to_csv(RES / f"dataset_scores_{size}.csv", index=False)
    cols = ["share"] + SCORES
    rep = [f"ReCaLL / Con-ReCall, Chronos-T5-{size}, first value left out; dataset score = mean over kept targets "
           f"(scores averaged over the 5 prefix sets); AUC(seen > unseen), one-sided permutation p ({N_PERM:,})", ""]
    for shape in sorted(D["shape"].unique()):
        Ds = D[D["shape"] == shape]
        for title, sub in [("all datasets", Ds), ("faithful: non-member prefix not matched", Ds[Ds.nm_kind != "matched"])]:
            res, ns, nu = auc_table(sub, cols, rng)
            rep.append(f"{shape}, {title} ({ns} seen vs {nu} unseen)")
            for c in cols:
                spread = ""
                if c != "share":
                    P = PS[(PS["shape"] == shape) & PS.dataset.isin(sub.dataset)]
                    a = [auc_table(P[P["set"] == k], [c], rng)[0][c][0] for k in sorted(P["set"].unique())]
                    spread = f"   5 sets: {min(a):.3f}-{max(a):.3f}"
                rep.append(f"  {c:14s} {res[c][0]:6.3f}  p {res[c][1]:.5f}{spread}")
            rep.append("")
    rep.append("Four cells (ReCaLL Figure 5): mean over datasets of the mean change per value (LL with prefix - LL "
               "alone) and of the share of targets hurt")
    Cn = C[C.label.isin(["seen", "unseen"])].assign(target=lambda x: x.label.map({"seen": "M", "unseen": "NM"}))
    for shape in sorted(Cn["shape"].unique()):
        g = Cn[Cn["shape"] == shape].groupby(["target", "prefix"])[["change", "hurt"]].mean()
        rep.append(f"  {shape}: " + "   ".join(f"{t}|{p}: change {r.change:+.3f}, hurt {r.hurt:.0%}"
                                           for (t, p), r in g.iterrows()))
    rep += ["", "Twin test (same non-member prefix; AUC over targets, old > 2026): recall, and LL0 (time-shift check)"]
    for old, new in TWINS:
        for shape in sorted(D["shape"].unique()):
            o, n = twin_t[old, shape], twin_t[new, shape]
            rep.append(f"  {old} vs {new}, {shape}: recall AUC {auc(o.recall, n.recall):.3f}   "
                       f"LL0 AUC {auc(o.ll0, n.ll0):.3f}   ({len(o)} vs {len(n)} targets)")
    (RES / f"report_{size}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
