"""Analysis helpers for the quantile-model experiments (Q1-Q4): from saved losses to dataset scores and AUCs.

Everything here is arithmetic on the files written by measure_q.py / finetune_q.py / mechanism_q.py
("compute once, score many times"); no model is loaded. Conventions as in notebooks/t5_results.ipynb:
Δ = loss without context − loss with context (positive = the context helped), averaged over runs per target;
CoDeC score = share of targets with Δ < 0; AUC at dataset level over (seen, unseen) pairs, ties 0.5.

    rows = load_rows("../outputs/ts_q1_sweep", "chronos-2", seed=0)
    pt = per_target(rows, rel=[("grp_same", "grp_noise")])
    ds = dataset_scores(pt)
    auc_summary(ds["score_grp_same"].unstack("seed"), labels)
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq


# ---------------------------------------------------------------- loading

def _step_means(table, column, first=None):
    """Mean of each row's per-step list (optionally only the first `first` steps), without Python loops."""
    lists = table.column(column).combine_chunks()
    if first is not None:
        lists = pc.list_slice(lists, 0, first)
    flat = pc.list_flatten(lists).to_numpy(zero_copy_only=False)
    parent = pc.list_parent_indices(lists).to_numpy(zero_copy_only=False)
    n = len(lists)
    sums = np.bincount(parent, weights=flat, minlength=n)
    counts = np.bincount(parent, minlength=n)
    return sums / np.maximum(counts, 1)


def _min_k(table, column, frac=0.2):
    """Mean of the worst `frac` of a row's per-step losses (the Min-K% idea for losses: highest losses)."""
    out = []
    for v in table.column(column).to_pylist():
        v = np.sort(np.asarray(v))[::-1]
        out.append(v[: max(1, int(np.ceil(frac * len(v))))].mean())
    return np.asarray(out)


def load_rows(out_dir, tag, seed, datasets=None, first=None, min_k=False):
    """One row per (dataset, target, run, condition): mean scaled quantile loss over all the model's levels (loss),
    over the 13 Chronos-2 levels (loss13; NaN for TimesFM), over levels 0.1-0.9 (loss9), and width80."""
    base = Path(out_dir) / tag / f"seed{seed}" / "qloss"
    frames = []
    for path in sorted(base.glob("*.parquet")):
        if datasets is not None and path.stem not in datasets:
            continue
        t = pq.read_table(path, columns=["dataset", "target", "run", "condition", "n_context", "qloss", "qloss13",
                                         "qloss9", "width80"])
        df = t.select(["dataset", "target", "run", "condition", "n_context", "width80"]).to_pandas()
        df["loss"] = _step_means(t, "qloss", first)
        df["loss13"] = _step_means(t, "qloss13", first)
        df.loc[t.column("qloss13").combine_chunks().value_lengths().to_numpy(zero_copy_only=False) == 0, "loss13"] = np.nan
        df["loss9"] = _step_means(t, "qloss9", first)
        if min_k:
            df["mink"] = _min_k(t, "qloss")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(base)
    out = pd.concat(frames, ignore_index=True)
    out["seed"] = seed
    return out


def load_quantiles(out_dir, tag, seed, dataset):
    """Stored quantiles (divided by the target's scale) for the no-context row and run 0: dict (target, condition)
    -> (Q, k) float32 array."""
    t = pq.read_table(Path(out_dir) / tag / f"seed{seed}" / "qloss" / f"{dataset}.parquet",
                      columns=["target", "run", "condition", "qloss", "quantiles"]).to_pandas()
    out = {}
    for r in t.itertuples():
        if len(r.quantiles):
            k = len(r.qloss)
            out[(r.target, r.condition)] = np.asarray(r.quantiles, dtype=np.float32).reshape(-1, k)
    return out


# ---------------------------------------------------------------- per target and per dataset

def per_target(rows, value="loss", rel=()):
    """Per (dataset, target): loss without context, run-averaged Δ for every condition (d_<cond>), and for each
    pair (a, b) in rel the run-averaged loss difference loss_b − loss_a (d_<a>-<b>: positive = a helped more than b)."""
    idx = ["dataset", "target"]
    none = rows[rows.condition == "none"].set_index(idx)[value]
    ctx = rows[rows.condition != "none"].pivot_table(index=idx + ["run"], columns="condition", values=value)
    out = pd.DataFrame({"loss_none": none})
    if "width80" in rows:
        out["width_none"] = rows[rows.condition == "none"].set_index(idx)["width80"]
    if "mink" in rows:
        out["mink_none"] = rows[rows.condition == "none"].set_index(idx)["mink"]
    d = (-ctx.sub(none, axis=0)).groupby(level=idx).mean()      # Δ = none − condition
    for c in d.columns:
        out["d_" + c] = d[c]
    for a, b in rel:
        if a in ctx and b in ctx:
            out[f"d_{a}-{b}"] = (ctx[b] - ctx[a]).groupby(level=idx).mean()
    return out


def dataset_scores(pt):
    """Per dataset: score_<x> = share of targets with Δ < 0, meand_<x> = mean Δ, plus static scores
    (loss_none, width_none, mink_none: means over targets; for losses, LOWER = more familiar)."""
    g = pt.groupby(level="dataset")
    out = {}
    for c in pt.columns:
        if c.startswith("d_"):
            out["score_" + c[2:]] = g[c].apply(lambda v: float((v.dropna() < 0).mean()))
            out["meand_" + c[2:]] = g[c].mean()
        else:
            out[c] = g[c].mean()
    return pd.DataFrame(out)


# ---------------------------------------------------------------- AUC, bootstrap, permutation (as in t5_results)

def groups(labels, datasets):
    seen = [d for d in datasets if labels.get(d) == "seen"]
    unseen = [d for d in datasets if labels.get(d) == "unseen"]
    return seen, unseen


def _auc(S, U):
    diff = S[..., :, None] - U[..., None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(-2, -1))


def _split(table, labels, higher):
    t = table if isinstance(table, pd.DataFrame) else table.to_frame()
    seen, unseen = groups(labels, t.index)
    sign = 1.0 if higher else -1.0
    S = sign * t.reindex(seen).to_numpy(float).T
    U = sign * t.reindex(unseen).to_numpy(float).T
    keep_s, keep_u = ~np.isnan(S).any(axis=0), ~np.isnan(U).any(axis=0)
    return S[:, keep_s], U[:, keep_u]


def auc_summary(table, labels, higher=True, perm=True, reps=2000, seed=0):
    """table: datasets x seeds. AUC per seed (mean reported), bootstrap 95% CI over datasets, permutation p."""
    S, U = _split(table, labels, higher)
    a = _auc(S, U)
    rng = np.random.default_rng(seed)
    iS = rng.integers(S.shape[1], size=(reps, S.shape[1]))
    iU = rng.integers(U.shape[1], size=(reps, U.shape[1]))
    boot = _auc(S[:, iS], U[:, iU]).mean(axis=0)
    out = dict(auc=float(a.mean()), seed_spread=float(a.max() - a.min()), ci_lo=float(np.percentile(boot, 2.5)),
               ci_hi=float(np.percentile(boot, 97.5)), n_seen=S.shape[1], n_unseen=U.shape[1])
    if perm:
        X, nS = np.concatenate([S, U], axis=1), S.shape[1]
        perms = np.argsort(np.random.default_rng(seed + 1).random((10000, X.shape[1])), axis=1)
        Xp = X[:, perms]
        null = _auc(Xp[..., :nS], Xp[..., nS:]).mean(axis=0)
        out["p_perm"] = float((1 + (null >= a.mean() - 1e-12).sum()) / (len(null) + 1))
    return out


def auc_table(ds, labels, columns, perm=True):
    """ds: dataset scores with a 'seed' level in the index -> one AUC row per column.
    Columns starting with loss/width/mink: lower = seen; meand_*: lower = seen; score_*: higher = seen."""
    rows = []
    for c in columns:
        if c not in ds:
            continue
        higher = c.startswith("score_") or c.startswith("ref_")
        table = ds[c].unstack("seed")
        rows.append(dict(score=c, higher_is_seen=higher, **auc_summary(table, labels, higher, perm)))
    return pd.DataFrame(rows).set_index("score")


# ---------------------------------------------------------------- controlled contamination (Q3)

def splits(n):
    """All ways to pick n // 2 of n items (boolean rows)."""
    return np.array([[i in c for i in range(n)] for c in itertools.combinations(range(n), n // 2)])


def did_all(change, split_rows):
    """change: array over the unseen datasets -> difference-in-differences (treated − control) for every split."""
    k = split_rows.sum(axis=1)
    return split_rows @ change / k - (~split_rows) @ change / (len(change) - k)


def series_auc(member_scores, nonmember_scores):
    """Series-level AUC (trained half vs held-out half), with a permutation p-value."""
    S, U = np.asarray(member_scores, float), np.asarray(nonmember_scores, float)
    S, U = S[~np.isnan(S)], U[~np.isnan(U)]
    obs = float(_auc(S, U))
    X = np.concatenate([S, U])
    rng = np.random.default_rng(0)
    null = np.array([_auc(*np.split(rng.permutation(X), [len(S)])) for _ in range(2000)])
    return dict(auc=obs, n_members=len(S), n_nonmembers=len(U),
                p_two_sided=float((1 + (np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12).sum()) / (len(null) + 1)))
