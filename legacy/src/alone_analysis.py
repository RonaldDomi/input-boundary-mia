"""No-context baselines from the target-alone runs (src/measure_alone.py), next to CoDeC's share score (NH2).

Per target (first value left out, as NH2's primary; the 63 scored values), higher = "looks seen":
  loss      mean log-prob of the values
  mink      Min-K% (Shi et al. 2024): mean log-prob of the lowest 20% of the values
  minkpp    Min-K%++ (Zhang et al. 2024): per value z = (log-prob - mu) / sigma, mean of the lowest 20% of z
  zlib      mean log-prob / zlib-compressed length (bytes) of the values' bin numbers (Carlini et al. 2021, CoDeC's
            third baseline): the loss relative to how simple the target is
  nn_<a>    noisy neighbours (Galli et al. 2024): mean log-prob of the target - average over its 10 neighbours, at
            noise strength alpha = a (x the model's value-embedding rms)
Per dataset: the mean over its targets. AUC(seen > unseen) over the named seen/unseen datasets with at least 30
targets (as NH2), one-sided permutation p; CoDeC's share score from the NH2 run of the same model alongside.
The noise strength is reported for all six values; picking the best one afterwards is optimistic.

    uv run python src/alone_analysis.py <mini|small|base|large>   -> outputs/alone_analysis/
"""

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import N_PERM, SEED, holm, perm_p, scores  # noqa: E402
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "alone_analysis"
SKIP, K = 1, 0.2
PRIMARY = ["loss", "mink", "minkpp", "zlib"]


def lowest_mean(x, k=K):
    """Mean of the lowest k share of each row (at least one value)."""
    m = max(1, int(np.ceil(k * x.shape[1])))
    return np.sort(x, axis=1)[:, :m].mean(1)


def target_scores(lp_path, nb_path, skip=SKIP):
    t = pq.read_table(lp_path).to_pandas()
    lp, mu, sd = (np.stack(t[c].to_numpy())[:, skip:].astype(np.float64) for c in ["logprobs", "mu", "sigma"])
    lab = np.stack(t.labels.to_numpy())[:, skip:].astype(np.int16)
    T = pd.DataFrame({"target": t.target, "loss": lp.mean(1), "mink": lowest_mean(lp),
                      "minkpp": lowest_mean((lp - mu) / np.maximum(sd, 1e-12)),
                      "zlib": lp.mean(1) / np.array([len(zlib.compress(r.tobytes())) for r in lab])})
    nb = pq.read_table(nb_path).to_pandas()
    nb["m"] = [float(np.mean(v[skip:])) for v in nb.logprobs]
    per = nb.groupby(["target", "alpha"]).m.mean().unstack()                    # target x alpha
    for a in per.columns:
        T[f"nn_{a:g}"] = T.loss.to_numpy() - per[a].reindex(T.target).to_numpy()
    return T


def main(size):
    RES.mkdir(parents=True, exist_ok=True)
    tag = f"chronos-t5-{size}"
    base = ROOT / "outputs" / f"alone_{size}" / tag / "seed2"
    rows = []
    for p in sorted((base / "logprobs").glob("*.parquet")):
        T = target_scores(p, base / "neighbours" / p.name)
        rows.append(dict(dataset=p.stem, label=ALL_DATASETS[p.stem]["label"], n=len(T),
                         **T.drop(columns="target").mean().to_dict()))
    D = pd.DataFrame(rows)
    nh2 = ROOT / "outputs" / f"nh2_{size}_s5"
    if (nh2 / tag / "seed2" / "logprobs").exists():
        S, _ = scores(nh2, tag, SKIP)
        D = D.merge(S[["dataset", "share"]], on="dataset", how="left")
    D.to_csv(RES / f"dataset_scores_{size}.csv", index=False)
    A = D[D.label.isin(["seen", "unseen"]) & (D.n >= 30)]
    seen, unseen = A[A.label == "seen"], A[A.label == "unseen"]
    rng = np.random.default_rng(SEED)
    cols = (["share"] if "share" in A else []) + PRIMARY + [c for c in A if c.startswith("nn_")]
    res = {c: perm_p(seen[c], unseen[c], rng) for c in cols}
    adj = dict(zip(PRIMARY, holm(np.array([res[c][1] for c in PRIMARY]))))
    rep = [f"Target alone, Chronos-T5-{size}, first value left out; {len(seen)} seen vs {len(unseen)} unseen named "
           f"datasets; dataset score = mean over targets; AUC(seen > unseen), one-sided permutation p ({N_PERM:,})",
           "", f"  {'score':10s} {'AUC':>6s} {'p':>9s} {'p Holm':>8s}   (Holm over the four primary scores)"]
    for c in cols:
        h = f"{adj[c]:8.4f}" if c in adj else " " * 8
        rep.append(f"  {c:10s} {res[c][0]:6.3f} {res[c][1]:9.5f} {h}")
    rep += ["", "share = CoDeC's share score (NH2, same model and targets), for comparison; nn_<a> = noisy neighbours at "
            "noise strength a (all six shown; choosing one afterwards is optimistic)"]
    (RES / f"report_{size}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
