"""Head-to-head of our score and TSFMAudit on their pool (docs/tsfmaudit-plan.md §13.4, §13.7).

Inputs: our TA1 outputs (outputs/ta1_ours), the harness outputs (outputs/ta2_eval: lpo/lpo.csv, splits/manifest.csv,
splits/oof_scores.csv, null/null_auroc.csv, …). Everything is unit-level unless stated, on the identical pairs and
splits for every method.

    uv run python src/ta2_compare.py            # prints all tables, writes outputs/ta2_eval/compare/*.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ta_analysis import (blind_scores, dataset_scores, label_vector, load_rows, per_target, pool_table, tier,  # noqa: E402
                         unit_of)

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "outputs" / "ta2_eval"
OURS = ROOT / "outputs" / "ta1_ours"
MODELS = {"chronos": "chronos-bolt-base", "tirex": "TiRex", "timesfm": "timesfm-2.0-500m-pytorch"}
LABELSETS = ["L1", "L2", "L2_q1", "L2_q0"]


# ---------------------------------------------------------------- labels and our scores

def labels(model, which):
    """{dataset: 1/0/None}; L2_q1 / L2_q0: L2 with every '?' set to seen / unseen."""
    if which in ("L1", "L2"):
        return label_vector(model, which)
    base = label_vector(model, "L2")
    fill = 1 if which == "L2_q1" else 0
    return {k: (fill if v is None else v) for k, v in base.items()}


def our_scores(model):
    """Dataset-level scores of ours (higher = seen): co-primaries, the flat-included matched row, the post-TA1
    median-Δ row, and the zero-shot loss baseline (sign flipped so that higher = seen)."""
    rows = load_rows(OURS, model)
    excl = dataset_scores(per_target(rows, drop_flat=True))
    incl = dataset_scores(per_target(rows, drop_flat=False))
    out = pd.DataFrame({"ours_matched": excl["score_pre_same_matched"],
                        "ours_matched_flatincl": incl["score_pre_same_matched"],
                        "ours_median_postTA1": -excl["med_pre_same_matched"],
                        "zeroshot_loss": -excl["loss_none"]})
    if "score_pre_same_shared" in excl:
        out["ours_shared"] = excl["score_pre_same_shared"]
    b = blind_scores()
    out["blind_tier"] = b["blind_tier"]
    out["blind_collection"] = b["blind_collection"]
    return out


def unit_means(series):
    df = pd.DataFrame({"v": series})
    df["unit"] = [unit_of(n) for n in df.index]
    return df.groupby("unit").v.mean()


def unit_label_map(model, which):
    lab = labels(model, which)
    out = {}
    for n, y in lab.items():
        u = unit_of(n)
        if y is None:
            out[u] = None
        elif out.get(u, y) is not None:
            out[u] = y if u not in out or out[u] == y else None
    return out


# ---------------------------------------------------------------- pair tables

def pair_table(model_key, which, variant="allref_det", option="primary", lpo_dir="lpo"):
    """Their cross-fitted pair outcomes K (non-dropped pairs) joined with every other method's K on the same pairs."""
    lpo = pd.read_csv(EVAL / lpo_dir / "lpo.csv")
    sel = lpo[(lpo.labels == which) & (lpo.variant == variant) & (lpo.option == option)]
    sel = sel[sel.model.astype(str).str.lower().str.contains(model_key)] if "model" in sel else sel
    sel = sel[sel.dropped_reason.isna() | (sel.dropped_reason == "")] if "dropped_reason" in sel else sel
    t = sel[["seen_unit", "unseen_unit", "K"]].rename(columns={"K": f"theirs_{variant}"}).copy()
    ours = our_scores(MODELS[model_key])
    for c in ours.columns:
        u = unit_means(ours[c])
        s, n = u.reindex(t.seen_unit).to_numpy(), u.reindex(t.unseen_unit).to_numpy()
        t[c] = (s > n) + 0.5 * (s == n)
        t.loc[np.isnan(s) | np.isnan(n), c] = np.nan
    t["tier_seen"] = [_unit_tier(u) for u in t.seen_unit]
    t["tier_unseen"] = [_unit_tier(u) for u in t.unseen_unit]
    return t.reset_index(drop=True)


_POOL = None


def _unit_tier(unit):
    global _POOL
    if _POOL is None:
        p = pool_table()
        _POOL = {unit_of(n): tier(n, s) for n, s in zip(p.name, p.source)}
    return _POOL[unit]


# ---------------------------------------------------------------- bootstrap over units (joint across models)

def _weighted_auc(t, col, cnt):
    w = t.seen_unit.map(cnt).to_numpy() * t.unseen_unit.map(cnt).to_numpy()
    k = t[col].to_numpy(dtype=float)
    ok = np.isfinite(k) & (w > 0)
    return float((w[ok] * k[ok]).sum() / w[ok].sum()) if w[ok].sum() > 0 else np.nan


def joint_bootstrap(tables, contrasts, reps=5000, seed=0, min_class=3):
    """tables: {model: pair table}; contrasts: list of (name, [(model, col_a, col_b or None)]) where each term is
    AUROC(col_a) − AUROC(col_b) (or − 0.5 if col_b is None). Estimate = mean of the terms. One draw of units from the
    shared universe is used by every model; a draw with < min_class seen or unseen units for a model is redrawn.
    Returns {name: dict(est, ci_lo, ci_hi, ci90_lo, ci90_hi, p_two, p_one_greater)}."""
    units = sorted(set().union(*[set(t.seen_unit) | set(t.unseen_unit) for t in tables.values()]))
    one = {u: 1 for u in units}

    def stat(cnt):
        res = {}
        for name, terms in contrasts:
            vals = []
            for m, a, b in terms:
                t = tables[m]
                va = _weighted_auc(t, a, cnt)
                vb = 0.5 if b is None else _weighted_auc(t, b, cnt)
                vals.append(va - vb)
            res[name] = float(np.mean(vals))
        return res

    est = stat(one)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in est}
    done = 0
    while done < reps:
        idx = rng.integers(len(units), size=len(units))
        cnt = pd.Series(np.bincount(idx, minlength=len(units)), index=units).to_dict()
        ok = True
        for t in tables.values():
            if sum(cnt[u] > 0 for u in set(t.seen_unit)) < min_class or \
               sum(cnt[u] > 0 for u in set(t.unseen_unit)) < min_class:
                ok = False
                break
        if not ok:
            continue
        for k, v in stat(cnt).items():
            draws[k].append(v)
        done += 1
    out = {}
    for k, v in draws.items():
        v = np.asarray(v)
        out[k] = dict(est=est[k], ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5),
                      ci90_lo=np.percentile(v, 5), ci90_hi=np.percentile(v, 95),
                      p_two=min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), p_one_greater=(v <= 0).mean())
    return out


def holm(ps):
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


# ---------------------------------------------------------------- their splits: FP-0 for every method

def _safe(fn, y, *a):
    return float("nan") if len(np.unique(y)) < 2 else float(fn(y, *a))


def fp0_table(which, n_jitter=100):
    """Every method on their 30 splits (identical test sets; their score where used), their FP-0 rule."""
    man = pd.read_csv(EVAL / "splits" / "manifest.csv")
    oof = pd.read_csv(EVAL / "splits" / "oof_scores.csv")
    rows = []
    for mk, model in MODELS.items():
        m = man[(man.labels == which) & man.candidate.astype(str).str.lower().str.contains(mk)] \
            if "candidate" in man else man[man.labels == which]
        o = oof[(oof.labels == which) & oof.candidate.astype(str).str.lower().str.contains(mk)] \
            if "candidate" in oof else oof[oof.labels == which]
        ours = our_scores(model)
        base = lambda d: d.split("/", 1)[1] if str(d).startswith("pretrain/") else d
        methods = {c: ours[c] for c in ours.columns}
        for variant in sorted(o.variant.unique()):
            ov = o[(o.variant == variant) & (o.used.astype(bool))]
            methods[f"theirs_{variant}"] = None
            for col, values in list(methods.items()):
                if not col.startswith("theirs_") and variant != "allref_det":
                    continue
                if col.startswith("theirs_") and col != f"theirs_{variant}":
                    continue
                per = {k: [] for k in ["auroc", "mcc", "macro_f1", "balanced_acc"]}
                py, pp = [], []
                for split, g in ov.groupby("split"):
                    mc = m[(m.split == split) & (m.role == "calib")]
                    if col.startswith("theirs_"):
                        s_t, y_t, tau = g.score.to_numpy(), g.y.to_numpy(), float(g.tau.iloc[0])
                    else:
                        s_t = np.array([values.get(base(d), np.nan) for d in g.dataset])
                        y_t = g.y.to_numpy()
                        s_c = np.array([values.get(base(d), np.nan) for d in mc.dataset])
                        clean = s_c[(mc.y.to_numpy() == 0) & np.isfinite(s_c)]
                        tau = clean.max() if len(clean) else np.inf
                        if col.startswith("blind_"):        # jitter tie-break, mean over draws (seed 0)
                            rng = np.random.default_rng(0)
                            js = []
                            for _ in range(n_jitter):
                                jt = s_t + rng.uniform(0, 1e-3, len(s_t))
                                jc = clean + rng.uniform(0, 1e-3, len(clean))
                                js.append((jt > jc.max()).astype(int))
                    ok = np.isfinite(s_t)
                    pred = (s_t[ok] > tau).astype(int)
                    yy = y_t[ok]
                    per["auroc"].append(_safe(roc_auc_score, yy, s_t[ok]))
                    per["mcc"].append(_safe(matthews_corrcoef, yy, pred))
                    per["macro_f1"].append(_safe(lambda a, b: f1_score(a, b, average="macro"), yy, pred))
                    per["balanced_acc"].append(_safe(balanced_accuracy_score, yy, pred))
                    py += yy.tolist(); pp += pred.tolist()
                py, pp = np.asarray(py), np.asarray(pp)
                rows.append(dict(model=mk, labels=which, method=col,
                                 **{f"{k}_mean": np.nanmean(v) for k, v in per.items()},
                                 mcc_pooled=_safe(matthews_corrcoef, py, pp),
                                 tpr_pooled=pp[py == 1].mean() if (py == 1).any() else np.nan,
                                 fpr_pooled=pp[py == 0].mean() if (py == 0).any() else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    out = EVAL / "compare"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    lpo = pd.read_csv(EVAL / "lpo" / "lpo.csv")
    print("lpo columns:", list(lpo.columns), "models:", lpo.model.unique() if "model" in lpo else None)

    # Table A: unit AUROC on identical pairs, per model x label set
    rowsA, tables = [], {}
    for which in LABELSETS:
        for mk in MODELS:
            t = pair_table(mk, which, "allref_det")
            for v in ["allref", "noref"]:
                try:
                    tv = pair_table(mk, which, v)[["seen_unit", "unseen_unit", f"theirs_{v}"]]
                    t = t.merge(tv, on=["seen_unit", "unseen_unit"], how="left")
                except Exception:
                    pass
            tables[(mk, which)] = t
            for c in [c for c in t.columns if c not in ("seen_unit", "unseen_unit", "tier_seen", "tier_unseen")]:
                k = t[c].to_numpy(dtype=float)
                same = (t.tier_seen == t.tier_unseen).to_numpy()
                rowsA.append(dict(labels=which, model=mk, method=c, auroc=np.nanmean(k),
                                  auroc_within_tier=np.nanmean(k[same]) if same.any() else np.nan,
                                  n_pairs=int(np.isfinite(k).sum()), n_seen=t.seen_unit.nunique(),
                                  n_unseen=t.unseen_unit.nunique()))
    A = pd.DataFrame(rowsA)
    A.to_csv(out / "table_A_unit_auroc.csv", index=False)
    print("\n=== Table A: unit-level AUROC on identical pairs (theirs = leave-pair-out cross-fitted)")
    print(A.pivot_table(index=["labels", "method"], columns="model", values="auroc").round(3).to_string())

    # Table C: hypotheses
    L2 = {mk: tables[(mk, "L2")] for mk in MODELS}
    L1 = {mk: tables[(mk, "L1")] for mk in MODELS}
    fam1 = joint_bootstrap(L2, [
        ("H1", [(m, "ours_matched", "theirs_allref_det") for m in MODELS]),
        ("H2", [(m, "ours_shared", "theirs_allref_det") for m in ["chronos", "tirex"]]),
        ("H1_flatincl", [(m, "ours_matched_flatincl", "theirs_allref_det") for m in MODELS]),
        ("H1_secondary_tirex_timesfm", [(m, "ours_matched", "theirs_allref_det") for m in ["tirex", "timesfm"]]),
        ("H5_theirs_vs_0.5_L2", [(m, "theirs_allref_det", None) for m in MODELS]),
    ])
    fam2 = joint_bootstrap(L1, [
        ("H4", [(m, "theirs_allref_det", "blind_tier") for m in MODELS]),
        ("H4_ours_descriptive", [(m, "ours_matched", "blind_tier") for m in MODELS]),
    ])
    C = pd.DataFrame({**fam1, **fam2}).T
    h12 = holm({k: C.loc[k, "p_two"] for k in ["H1", "H2"]})
    C["p_holm"] = pd.Series(h12)
    C["tost_0.20"] = (C.ci90_lo > -0.2) & (C.ci90_hi < 0.2)
    C.to_csv(out / "table_C_hypotheses.csv")
    print("\n=== Table C: hypotheses (two-sided percentile bootstrap over units, joint across models)")
    print(C.round(3).to_string())

    # H5: their tier-stratified AUROC (pairs within the same tier), L1 and L2
    rows5 = []
    for which, tabs in [("L1", L1), ("L2", L2)]:
        strat = {}
        for mk, t in tabs.items():
            st = t[t.tier_seen == t.tier_unseen].copy()
            if len(st) and st.seen_unit.nunique() >= 3 and st.unseen_unit.nunique() >= 3:
                strat[mk] = st
        if strat:
            r = joint_bootstrap(strat, [("H5_theirs", [(m, "theirs_allref_det", None) for m in strat]),
                                        ("H5_ours_descriptive", [(m, "ours_matched", None) for m in strat])])
            for k, v in r.items():
                rows5.append(dict(labels=which, test=k, models=",".join(strat), **v))
    H5 = pd.DataFrame(rows5)
    H5.to_csv(out / "table_H5.csv", index=False)
    print("\n=== H5: tier-stratified AUROC − 0.5")
    print(H5.round(3).to_string(index=False))

    # permutation null for their cross-fitted AUROC
    nullf = EVAL / "null" / "null_auroc.csv"
    if nullf.exists():
        nl = pd.read_csv(nullf)
        print("\n=== Permutation null (their All Ref+Det, refit LPO, 200 perms x 150 pairs)")
        for (mk, which), t in tables.items():
            g = nl[(nl.labels == which) & nl.model.astype(str).str.lower().str.contains(mk)] if "model" in nl else nl
            if len(g):
                real = np.nanmean(t["theirs_allref_det"])
                col = "auroc" if "auroc" in g else g.columns[-1]
                print(f"{mk:8s} {which}: real {real:.3f} | null mean {g[col].mean():.3f} sd {g[col].std():.3f} "
                      f"95% [{g[col].quantile(.025):.3f}, {g[col].quantile(.975):.3f}] | p(null >= real) "
                      f"{(1 + (g[col] >= real).sum()) / (1 + len(g)):.3f}")

    # Table B: their splits, FP-0
    for which in ["L1", "L2"]:
        try:
            B = fp0_table(which)
            B.to_csv(out / f"table_B_fp0_{which}.csv", index=False)
            print(f"\n=== Table B ({which}): their 30 splits, FP-0, identical test sets")
            print(B.round(3).to_string(index=False))
        except Exception as e:
            print(f"Table B {which} failed: {e!r}")


if __name__ == "__main__":
    main()
