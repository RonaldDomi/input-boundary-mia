"""Analysis helpers for the TSFMAudit comparison (docs/tsfmaudit-plan.md v1): dataset scores, units, labels, AUROC,
blind baselines, and TSFMAudit's FP-0 split protocol.

The split protocol is reimplemented here from the description in their paper (§5.1, App. B.1) and a reading of
their evaluator (sft_audit_eval.py: _dataset_family, _build_units, _sample_split_units, _make_repeated_splits,
_select_tau_by_fp_k; rule S0 = FP-0): 30 repeats, seed random_state + 10007 * r, calibration = about 80% of the
clean units plus leaked units 1:1, test = the rest, threshold tau = the highest clean calibration score, prediction
"leaked" if score > tau, metrics per split then averaged. No code of theirs is imported or run.

    rows = load_rows("../outputs/ta1_ours", "chronos-bolt-base")
    ds = dataset_scores(per_target(rows))
    labels = label_vector("chronos-bolt-base", "L2")
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
POOL_CSV = ROOT / "metadata" / "tsfmaudit_pool.csv"

# model tag -> (their Table 7 column, our documentation column)
LABEL_COLUMNS = {"chronos-bolt-base": ("Ch_table7", "ChronosBolt_doc"),
                 "TiRex": ("Ti_table7", "TiRex_doc"),
                 "timesfm-2.0-500m-pytorch": ("TF_table7", "TimesFM2_doc")}

GIFT_ORDER = ["bitbrains_fast_storage/H", "bitbrains_rnd/H", "LOOP_SEATTLE/H", "M_DENSE/H", "SZ_TAXI/H", "electricity/H",
              "electricity/W", "hierarchical_sales/D", "kdd_cup_2018_with_missing/D", "kdd_cup_2018_with_missing/H",
              "solar/D", "saugeenday/D", "us_births/D", "bizitobs_service", "covid_deaths", "m4_daily", "m4_hourly",
              "m4_monthly", "m4_quarterly", "m4_weekly", "m4_yearly", "restaurant", "temperature_rain_with_missing"]


# ---------------------------------------------------------------- pool, labels, units

def pool_table():
    return pd.read_csv(POOL_CSV, dtype=str, keep_default_na=False)


def their_order():
    """Datasets in the order their probe scripts write them (GIFT list, then sorted pretrain/<name>), with the
    names their evaluator sees ("pretrain/<name>" for pretrain datasets)."""
    p = pool_table()
    gift = [n for n in GIFT_ORDER if n in set(p.name)]
    pre = sorted(f"pretrain/{n}" for n in p.loc[p.source == "gift_pretrain", "name"])
    return gift + pre


def their_name(name, source):
    return f"pretrain/{name}" if source == "gift_pretrain" else name


def label_vector(model, which):
    """{dataset name: 1 seen / 0 unseen / None uncertain}; which = 'L1' (Table 7) or 'L2' (documentation)."""
    col = LABEL_COLUMNS[model][0 if which == "L1" else 1]
    p = pool_table()
    return {n: (1 if v == "Y" else 0 if v == "N" else None) for n, v in zip(p.name, p[col])}


def unit_of(name):
    """Analysis unit (plan section 4): ERA5, CMIP6, LargeST years collapsed; GIFT frequency variants together."""
    if re.match(r"era5_\d+", name):
        return "era5"
    if re.match(r"cmip6_\d+", name):
        return "cmip6"
    if re.match(r"largest_\d+", name):
        return "largest"
    return name.split("/")[0]


def tier(name, source):
    """Blind baseline: 2 = GIFT-Eval, 1 = other pretrain, 0 = climate (ERA5/CMIP6)."""
    if source == "gift":
        return 2
    return 0 if unit_of(name) in ("era5", "cmip6") else 1


# ---------------------------------------------------------------- loading our scores

def _step_means(table, column):
    lists = table.column(column).combine_chunks()
    flat = pc.list_flatten(lists).to_numpy(zero_copy_only=False)
    parent = pc.list_parent_indices(lists).to_numpy(zero_copy_only=False)
    n = len(lists)
    return np.bincount(parent, weights=flat, minlength=n) / np.maximum(np.bincount(parent, minlength=n), 1)


def load_rows(out_dir, tag):
    """One row per (dataset, target, run, condition): mean qloss9 (loss), mean |y - median| / s (ae), width80."""
    frames = []
    for path in sorted((Path(out_dir) / tag / "qloss").glob("*.parquet")):
        t = pq.read_table(path, columns=["dataset", "target", "run", "condition", "own_std", "width80", "qloss9", "ae50"])
        df = t.select(["dataset", "target", "run", "condition", "own_std", "width80"]).to_pandas()
        df["loss"] = _step_means(t, "qloss9")
        df["ae"] = _step_means(t, "ae50")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def per_target(rows, value="loss", drop_flat=True):
    """Per (dataset, target): loss without context, and run-averaged Δ = none − condition for every condition."""
    if drop_flat:
        rows = rows[rows.own_std > 1e-6]
    idx = ["dataset", "target"]
    none = rows[rows.condition == "none"].set_index(idx)
    ctx = rows[rows.condition != "none"].pivot_table(index=idx + ["run"], columns="condition", values=value)
    out = pd.DataFrame({"loss_none": none[value], "width_none": none["width80"]})
    d = (-ctx.sub(none[value], axis=0)).groupby(level=idx).mean()
    for c in d.columns:
        out["d_" + c] = d[c]
    return out


def dataset_scores(pt):
    """Per dataset: score_<c> = share of targets with Δ < 0 (higher = seen), med_<c> = median Δ (lower = seen),
    loss_none / width_none means (lower = seen)."""
    g = pt.groupby(level="dataset")
    out = {"loss_none": g["loss_none"].mean(), "width_none": g["width_none"].mean(), "n_targets": g.size()}
    for c in [c for c in pt.columns if c.startswith("d_")]:
        out["score_" + c[2:]] = g[c].apply(lambda v: float((v.dropna() < 0).mean()))
        out["med_" + c[2:]] = g[c].median()
    return pd.DataFrame(out)


def higher_is_seen(column):
    return column.startswith("score_") or column.startswith("blind_")


# ---------------------------------------------------------------- AUROC at unit level

def unit_table(values, labels):
    """values: Series indexed by dataset; labels: {dataset: 1/0/None}. Unit means of values; a unit whose datasets
    have different labels, or any uncertain label, is dropped."""
    df = pd.DataFrame({"v": values, "y": pd.Series(labels).reindex(values.index)})
    df["unit"] = [unit_of(n) for n in df.index]
    rows = []
    for u, g in df.groupby("unit"):
        ys = set(g.y.tolist())
        if len(ys) == 1 and None not in ys and not any(pd.isna(list(ys))):
            rows.append(dict(unit=u, v=g.v.mean(), y=int(next(iter(ys)))))
    return pd.DataFrame(rows).set_index("unit")


def _auc(s, u):
    diff = s[..., :, None] - u[..., None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(-2, -1))


def unit_auroc(values, labels, higher=True, reps=2000, seed=0):
    """AUROC over units (seen vs unseen), bootstrap 95% CI over units, permutation p (one-sided)."""
    t = unit_table(values, labels).dropna()
    v = t.v.to_numpy() * (1 if higher else -1)
    S, U = v[t.y.to_numpy() == 1], v[t.y.to_numpy() == 0]
    a = float(_auc(S, U))
    rng = np.random.default_rng(seed)
    boot = _auc(S[rng.integers(len(S), size=(reps, len(S)))], U[rng.integers(len(U), size=(reps, len(U)))])
    X = np.concatenate([S, U])
    perm = np.argsort(np.random.default_rng(seed + 1).random((10000, len(X))), axis=1)
    null = _auc(X[perm][:, :len(S)], X[perm][:, len(S):])
    return dict(auc=a, ci_lo=float(np.percentile(boot, 2.5)), ci_hi=float(np.percentile(boot, 97.5)),
                p=float((1 + (null >= a - 1e-12).sum()) / (len(null) + 1)), n_seen=len(S), n_unseen=len(U))


def paired_unit_diff(values_a, values_b, labels, higher_a=True, higher_b=True, reps=5000, seed=0):
    """AUROC(a) − AUROC(b) on the same units, paired bootstrap over units: estimate, CI, one-sided p (diff <= 0)."""
    ta = unit_table(values_a, labels).dropna()
    tb = unit_table(values_b, labels).dropna()
    common = ta.index.intersection(tb.index)
    y = ta.loc[common, "y"].to_numpy()
    va = ta.loc[common, "v"].to_numpy() * (1 if higher_a else -1)
    vb = tb.loc[common, "v"].to_numpy() * (1 if higher_b else -1)
    si, ui = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    est = float(_auc(va[si], va[ui]) - _auc(vb[si], vb[ui]))
    rng = np.random.default_rng(seed)
    bs, bu = si[rng.integers(len(si), size=(reps, len(si)))], ui[rng.integers(len(ui), size=(reps, len(ui)))]
    boot = _auc(va[bs], va[bu]) - _auc(vb[bs], vb[bu])
    return dict(diff=est, ci_lo=float(np.percentile(boot, 2.5)), ci_hi=float(np.percentile(boot, 97.5)),
                p=float((boot <= 0).mean()), n_units=len(common))


# ---------------------------------------------------------------- TSFMAudit's FP-0 split protocol (reimplemented)

def _family(name):
    parts = name.split("/")
    if len(parts) <= 1:
        return name
    if parts[0] == "pretrain":
        return "/".join(parts[:2])
    return parts[0]


def _units(names, y):
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(_family(n), []).append(i)
    units, labels = [], []
    for idxs in groups.values():
        vals = {int(y[i]) for i in idxs}
        if len(vals) == 1:
            units.append(idxs)
            labels.append(vals.pop())
        else:
            for i in idxs:
                units.append([i])
                labels.append(int(y[i]))
    return units, np.asarray(labels)


def _sample_split(rng, units, unit_labels, clean_frac=0.8, leaked_ratio=1.0):
    clean = [u for u in range(len(units)) if unit_labels[u] == 0]
    leaked = [u for u in range(len(units)) if unit_labels[u] == 1]
    total_clean = sum(len(units[u]) for u in clean)
    total_leaked = sum(len(units[u]) for u in leaked)
    if total_clean == 0:
        return None
    target_clean = max(1, min(int(round(clean_frac * total_clean)), total_clean))
    rng.shuffle(clean)
    calib, n_clean = [], 0
    for u in clean:
        if total_clean - (n_clean + len(units[u])) == 0 and total_clean > 1 and n_clean > 0:
            continue
        calib.append(u)
        n_clean += len(units[u])
        if n_clean >= target_clean:
            break
    target_leaked = min(int(round(leaked_ratio * n_clean)), total_leaked)
    if total_leaked > 0 and target_leaked == 0:
        target_leaked = 1
    rng.shuffle(leaked)
    n_leaked = 0
    for u in leaked:
        if total_leaked - (n_leaked + len(units[u])) == 0 and total_leaked > 1 and n_leaked > 0:
            continue
        calib.append(u)
        n_leaked += len(units[u])
        if n_leaked >= target_leaked:
            break
    if total_leaked > 0 and len({unit_labels[u] for u in calib}) < 2:
        return None
    calib_idx = [i for u in calib for i in units[u]]
    test_idx = [i for u in range(len(units)) if u not in set(calib) for i in units[u]]
    return np.asarray(calib_idx), np.asarray(test_idx)


def their_splits(names, y, n_repeats=30, random_state=0):
    units, unit_labels = _units(names, y)
    out = []
    for r in range(n_repeats):
        rng = np.random.default_rng(int(random_state) + 10007 * r)
        for _ in range(200):
            s = _sample_split(rng, units, unit_labels)
            if s is not None:
                out.append(s)
                break
    return out


def fp0_evaluate(scores, labels, higher=True):
    """Their protocol for one score: scores {dataset: value}, labels {dataset: 1/0/None} (uncertain dropped).
    Returns per-split mean of AUROC, AUPRC, MCC, Macro-F1, balanced accuracy (their Table 2 way), pooled values,
    and TPR over unique positive datasets / realised test FPR."""
    p = pool_table()
    names, y, s = [], [], []
    for n in their_order():
        base = n.split("/", 1)[1] if n.startswith("pretrain/") else n
        if labels.get(base) is None or base not in scores or not np.isfinite(scores[base]):
            continue
        names.append(n)
        y.append(labels[base])
        s.append(scores[base] * (1 if higher else -1))
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    per = {k: [] for k in ["auroc", "auprc", "mcc", "macro_f1", "balanced_acc"]}
    pooled_y, pooled_p, pooled_s, hits = [], [], [], {}
    for calib, test in their_splits(names, y):
        tau = s[calib][y[calib] == 0].max()
        yt, st = y[test], s[test]
        pt = (st > tau).astype(int)
        if len(np.unique(yt)) == 2:
            per["auroc"].append(roc_auc_score(yt, st))
            per["auprc"].append(average_precision_score(yt, st))
            per["mcc"].append(matthews_corrcoef(yt, pt))
            per["macro_f1"].append(f1_score(yt, pt, average="macro"))
            per["balanced_acc"].append(balanced_accuracy_score(yt, pt))
        pooled_y += yt.tolist(); pooled_p += pt.tolist(); pooled_s += st.tolist()
        for i in test[yt == 1]:
            hits.setdefault(names[i], []).append(int(st[test == i][0] > tau))
    py, pp = np.asarray(pooled_y), np.asarray(pooled_p)
    out = {f"{k}_mean": float(np.mean(v)) for k, v in per.items()}
    out.update(mcc_pooled=float(matthews_corrcoef(py, pp)), auroc_pooled=float(roc_auc_score(py, pooled_s)),
               fpr_test=float(pp[py == 0].mean()), tpr_unique=float(np.mean([np.mean(v) for v in hits.values()])),
               n_unique_pos=len(hits), n_splits=len(per["mcc"]), n_datasets=len(names), n_pos=int(y.sum()))
    return out


def blind_scores():
    """Model-free dataset descriptions: collection (GIFT = 1), not-climate, tier (GIFT > other pretrain > climate)."""
    p = pool_table()
    return pd.DataFrame({"blind_collection": [float(s == "gift") for s in p.source],
                         "blind_notclimate": [float(unit_of(n) not in ("era5", "cmip6")) for n in p.name],
                         "blind_tier": [float(tier(n, s)) for n, s in zip(p.name, p.source)]}, index=p.name)
