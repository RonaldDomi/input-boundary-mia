"""Prefix-swap runs (jobs/make_swap_configs.py, jobs 1286-1289): does a prefix's MEMBERSHIP matter once its source is
held fixed? Every target got, from five foreign sources ("families"), a member prefix (the source's trained data, M)
and a non-member prefix (the same source in 2026, NM), 5 fixed sets of 2 pieces of up to 256 values.

Per target (first value left out; mean log-prob LL, averaged over the 5 sets; LL0 = target alone, measure_alone):
  d        LL(x | M) - LL(x | NM)              the member prefix's advantage, same source
  recall   LL(x | NM) / LL(x)                  faithful ReCaLL: the same fixed non-member prefix for every target
  conrecall (LL(x | NM) - LL(x | M)) / LL(x)    Con-ReCall, gamma = 1, with both prefixes from the same source
Per dataset: the mean over its targets. AUC(seen > unseen) over the named seen / unseen datasets, per family and for
the mean over families, leaving out each family's own datasets (where a prefix is the target's own data).
Predictions: if prefix membership matters (Con-ReCall's claim), seen targets prefer the member prefix more:
AUC(d) > 0.5 and AUC(conrecall) > 0.5. If only similarity matters, both are near 0.5.

    uv run python src/swap_analysis.py <mini|small|base|large>   -> outputs/swap_analysis/report_<size>.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import N_PERM, SEED, perm_p  # noqa: E402
from prefix_analysis import mean_ll  # noqa: E402
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "swap_analysis"
OWN = {"wiki": {"wiki_daily_100k", "wiki_pageviews_2026"}, "ushcn": {"ushcn_daily"},
       "uber": {"uber_tlc_hourly", "uber_tlc_daily"}, "ped": {"pedestrian_counts"}, "aemo": {"wind_farms_hourly"}}
FAMILIES = list(OWN)


def dataset_table(size, name):
    """Per family: dataset means of d, recall, conrecall, and of the changes with each prefix."""
    tag = f"chronos-t5-{size}"
    lp = pd.read_parquet(ROOT / "outputs" / f"swap_{size}" / tag / "seed2" / "logprobs" / f"{name}.parquet")
    lp["ll"] = mean_ll(lp["logprobs"])
    w = lp.groupby(["target", "side"])["ll"].mean().unstack()
    a = pd.read_parquet(ROOT / "outputs" / f"alone_{size}" / tag / "seed2" / "logprobs" / f"{name}.parquet",
                        columns=["target", "logprobs"])
    ll0 = pd.Series(mean_ll(a["logprobs"]), index=a["target"]).reindex(w.index)
    out = dict(dataset=name, label=ALL_DATASETS[name]["label"], n=len(w))
    for f in FAMILIES:
        m, nm = w[f"{f}:M"], w[f"{f}:NM2026"]
        out[f"d_{f}"] = (m - nm).mean()
        out[f"recall_{f}"] = (nm / ll0).mean()
        out[f"conrecall_{f}"] = ((nm - m) / ll0).mean()
        out[f"chM_{f}"] = (m - ll0).mean()
        out[f"chNM_{f}"] = (nm - ll0).mean()
    return out


def main(size):
    rng = np.random.default_rng(SEED)
    D = pd.DataFrame([dataset_table(size, n) for n in ALL_DATASETS if
                      (ROOT / "outputs" / f"swap_{size}" / f"chronos-t5-{size}" / "seed2" / "logprobs" / f"{n}.parquet").exists()])
    RES.mkdir(parents=True, exist_ok=True)
    D.to_csv(RES / f"dataset_scores_{size}.csv", index=False)
    A = D[D.label.isin(["seen", "unseen"]) & (D.n >= 30)]
    rep = [f"Prefix swap, Chronos-T5-{size}: AUC(seen > unseen) over datasets, the family's own datasets left out; "
           f"one-sided permutation p ({N_PERM:,})", "",
           f"  {'family':8s} {'d = M - NM':>18s} {'faithful ReCaLL':>18s} {'Con-ReCall g=1':>18s}   "
           f"change with M / NM prefix, seen | unseen"]
    for f in FAMILIES + ["mean"]:
        B = A[~A.dataset.isin(OWN[f])] if f != "mean" else A[~A.dataset.isin(set().union(*OWN.values()))]
        cols = {k: (B[[f"{k}_{g}" for g in FAMILIES]].mean(axis=1) if f == "mean" else B[f"{k}_{f}"])
                for k in ("d", "recall", "conrecall", "chM", "chNM")}
        s, u = B.label == "seen", B.label == "unseen"
        r = {k: perm_p(cols[k][s], cols[k][u], rng) for k in ("d", "recall", "conrecall")}
        rep.append(f"  {f:8s} " + " ".join(f"{r[k][0]:8.3f} (p {r[k][1]:.3f})" for k in ("d", "recall", "conrecall")) +
                   f"   {cols['chM'][s].mean():+.3f} / {cols['chNM'][s].mean():+.3f} | "
                   f"{cols['chM'][u].mean():+.3f} / {cols['chNM'][u].mean():+.3f}   ({s.sum()} vs {u.sum()})")
    rep += ["", "Positive control: the family's own seen dataset (its member prefix is its own data): mean d"]
    for f in FAMILIES:
        own = D[D.dataset.isin(OWN[f]) & (D.label == "seen")]
        rep.append(f"  {f:8s} " + ", ".join(f"{r.dataset} {r[f'd_{f}']:+.3f}" for _, r in own.iterrows()) +
                   f"   (other seen datasets: {A[(A.label == 'seen') & ~A.dataset.isin(OWN[f])][f'd_{f}'].mean():+.3f})")
    (RES / f"report_{size}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
