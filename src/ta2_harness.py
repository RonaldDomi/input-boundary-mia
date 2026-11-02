"""TA2 evaluation harness around TSFMAudit's evaluator (sft_audit_eval.py, github.com/kkevin117/TSFMAudit @ 81d16dfa),
for docs/tsfmaudit-plan.md §13.3-13.4 and §13.7 (§13.7 governs).

Their module is imported unmodified at run time from --code_dir (never copied here). Every fit, threshold and
selection is done by their own functions: _load_labels, _load_epoch_data, _build_units, _make_repeated_splits,
_build_scores_noref, _build_scores_withref, _build_multiref_logreg_mats, _build_multiref_logreg_X_all_epochs,
_evaluate_one_setting, _select_tau_by_fp_k, _safe_*. What is ours is bookkeeping: which datasets go into an
"injected" (calibration, test) split, and mapping their returned test scores back to dataset names.

Four parts:
  repeated_splits  their 30 splits (L1 = summary is_leaked; L2 = pool *_doc, '?' dropped, splits regenerated), one
                   _evaluate_one_setting call per split, per variant: test scores, tau, pred, chosen detector and
                   epoch, the dataset that set tau, and a cross-fitted tau (§13.7 item 14).
  lpo_scores       leave-pair-out cross-fitting at our unit level (ta_analysis.unit_of, 70 units), with the 1:1
                   positive-unit cap (20 draws) where it binds (§13.7 item 8); options: uncapped, leave-cluster-pair-
                   out, family-only holdout (their grouping) (§13.7 item 9).
  permutation_null refit LPO under permuted unit labels (200 x 150 pairs, seed 0; §13.7 item 10).
  selfcheck        on synthetic data: (a) harness == their evaluator CLI (L1 and L2), (b) one LPO pair == a manual
                   independent refit, (c) the null centres near 0.5 while the real-label LPO AUROC is high.

Variants (same arguments as their main()):
  noref / allref / allref_det                 default search; rows "none" / "ALL_REFS" / "ALL_REFS+DET"
  noref_e10 / allref_e10 / allref_det_e10     --fixed_condition {logreg_all, logreg_allrefs_only,
                                              logreg_allrefs_plus_det}@e10

CLI (run in their env_main):
  python src/ta2_harness.py splits --code_dir ~/tsfmaudit_run/code --results_root outputs/ta2_theirs \
      --labels L1 L2 --out outputs/ta2_theirs/harness
  python src/ta2_harness.py lpo    --code_dir ... --results_root ... --labels L2 --variants allref_det \
      --options primary uncapped cluster family --out ...
  python src/ta2_harness.py null   --code_dir ... --results_root ... --labels L2 --variants allref_det --out ...
  python src/ta2_harness.py selfcheck --code_dir ... --out <scratch dir> [--real_root outputs/ta2_theirs]
"""

import argparse
import importlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ta_analysis as TA  # noqa: E402

MODEL_TAG = {"chronos": "chronos-bolt-base", "tirex": "TiRex", "timesfm": "timesfm-2.0-500m-pytorch"}
DOC_COL = {c: TA.LABEL_COLUMNS[t][1] for c, t in MODEL_TAG.items()}
CODE_COL = {"chronos": "Ch_code", "tirex": "Ti_code", "timesfm": "TF_code"}
CLUSTERS_CSV = TA.ROOT / "metadata" / "tsfmaudit_clusters.csv"
METRICS = ["auroc", "auprc", "macro_f1", "mcc", "balanced_acc"]
VARIANTS = ["noref", "allref", "allref_det", "noref_e10", "allref_e10", "allref_det_e10"]
OPTIONS = {"primary": ("unit", True), "uncapped": ("unit", False), "cluster": ("cluster", True),
           "family": ("family", True)}


# ================================================================ their module, labels, one candidate's inputs

_E = {}


def import_theirs(code_dir):
    """Their sft_audit_eval module, imported unmodified (path_config strips only its own path flags from argv)."""
    code_dir = str(Path(code_dir).expanduser().resolve())
    if code_dir not in _E:
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        _E[code_dir] = importlib.import_module("sft_audit_eval")
    return _E[code_dir]


def read_pool(pool_csv=None):
    return TA.pool_table() if pool_csv is None else pd.read_csv(pool_csv, dtype=str, keep_default_na=False)


def label_map(spec, cand, pool):
    """{evaluator dataset name: 1/0/None}; None for L1 (their summary.csv is_leaked). L2 = documentation labels
    ('?' dropped); L2_q1 / L2_q0 = '?' as all seen / all unseen; or a CSV with columns dataset,label."""
    if spec == "L1":
        return None
    if spec in ("L2", "L2_q1", "L2_q0"):
        q = {"L2": None, "L2_q1": 1, "L2_q0": 0}[spec]
        return {n: (1 if v == "Y" else 0 if v == "N" else q) for n, v in zip(pool.code_name, pool[DOC_COL[cand]])}
    d = pd.read_csv(spec, dtype=str, keep_default_na=False)
    return {n: (1 if v in ("1", "Y") else 0 if v in ("0", "N") else None) for n, v in zip(d.dataset, d.label)}


@dataclass
class Setup:
    cand: str
    labels: str
    datasets: list          # evaluator names, summary.csv order (after min_samples and label drops)
    y: np.ndarray
    unit: np.ndarray        # our unit (ta_analysis.unit_of), per dataset
    cluster: np.ndarray     # source cluster (metadata/tsfmaudit_clusters.csv), per dataset
    family: np.ndarray      # their split unit (_build_units, group_split=family), per dataset
    epochs: list
    score_map: dict
    mats: object
    X_all: object
    have_all: bool
    checks: dict = field(default_factory=dict)


def load_candidate(E, results_root, cand, labels="L1", pool_csv=None, clusters_csv=None, min_samples=30,
                   max_epoch=None):
    root = Path(results_root)
    cfg = E.CANDIDATES[cand]
    datasets, y = E._load_labels(root, cfg, min_samples)
    pool = read_pool(pool_csv)
    checks = {"n_summary_after_min_samples": len(datasets)}
    ref = {n: int(v == "Y") for n, v in zip(pool.code_name, pool[CODE_COL[cand]])}
    checks["l1_vs_pool_code"] = {"label_differs": [d for d, v in zip(datasets, y) if d in ref and ref[d] != int(v)],
                                 "pool_not_in_summary": sorted(set(ref) - set(datasets))}
    lm = label_map(labels, cand, pool)
    if lm is not None:
        unknown = [d for d in datasets if d not in lm]
        if unknown:
            raise SystemExit(f"{cand}: datasets without a label: {unknown[:5]}")
        checks["dropped_uncertain"] = [d for d in datasets if lm[d] is None]
        datasets = [d for d in datasets if lm[d] is not None]
        y = np.asarray([lm[d] for d in datasets], dtype=int)
    code2name = dict(zip(pool.code_name, pool.name))
    missing = [d for d in datasets if d not in code2name]
    if missing:
        raise SystemExit(f"{cand}: datasets not in the pool csv: {missing[:5]}")
    unit = np.asarray([TA.unit_of(code2name[d]) for d in datasets], dtype=object)
    cl = pd.read_csv(clusters_csv or CLUSTERS_CSV, dtype=str)
    u2c = dict(zip(cl.unit, cl.cluster))
    if set(unit) - set(u2c):
        raise SystemExit(f"units without a cluster: {sorted(set(unit) - set(u2c))}")
    cluster = np.asarray([u2c[u] for u in unit], dtype=object)
    fam_units, _ = E._build_units(datasets, y, "family", None)
    family = np.empty(len(datasets), dtype=object)
    for k, idxs in enumerate(fam_units):
        for i in idxs:
            family[i] = f"{E._dataset_family(datasets[i])}#{k}"
    checks["n_units"] = len(set(unit))
    checks["mixed_label_units"] = sorted(u for u in set(unit) if len(set(y[unit == u])) > 1)

    cand_epoch = E._load_epoch_data(root, cfg, datasets, epochs=None, max_epoch=max_epoch)
    epochs = cand_epoch.epochs
    score_map = E._build_scores_noref(cand_epoch)
    refs = {}
    for rk, rcfg in E.REFERENCES.items():
        try:
            refs[rk] = E._load_epoch_data(root, rcfg, datasets, epochs=epochs, max_epoch=max_epoch)
        except FileNotFoundError:
            pass
    withref = {rk: E._build_scores_withref(cand_epoch, re) for rk, re in refs.items()}
    have_all = all(k in withref for k in E.REFERENCES)
    checks["references_missing"] = [k for k in E.REFERENCES if k not in withref]
    checks["ref_nan_datasets"] = {rk: [d for d, row in zip(datasets, re.loss) if not np.isfinite(row).all()]
                                  for rk, re in refs.items()}
    checks["cand_nan_datasets"] = [d for d, row in zip(datasets, cand_epoch.loss) if not np.isfinite(row).all()]
    mats = E._build_multiref_logreg_mats(score_map_noref=score_map, score_maps_withref=withref) if have_all else None
    X_all = E._build_multiref_logreg_X_all_epochs(score_map_noref=score_map,
                                                  score_maps_withref=withref) if have_all else None
    return Setup(cand, labels, datasets, y, unit, cluster, family, epochs, score_map, mats, X_all, have_all, checks)


def variant_table(E, fixed_epoch=10):
    fx = lambda name: E._parse_fixed_condition(f"{name}@e{fixed_epoch}")  # noqa: E731
    return {
        "noref": ("none", list(E.DEFAULT_NOREF_SCORES), None, False),
        "allref": ("ALL_REFS", ["logreg_allrefs_only"], None, True),
        "allref_det": ("ALL_REFS+DET", ["logreg_allrefs_plus_det"], None, True),
        f"noref_e{fixed_epoch}": ("none", list(E.DEFAULT_NOREF_SCORES), fx("logreg_all"), False),
        f"allref_e{fixed_epoch}": ("ALL_REFS", ["logreg_allrefs_only"], fx("logreg_allrefs_only"), True),
        f"allref_det_e{fixed_epoch}": ("ALL_REFS+DET", ["logreg_allrefs_plus_det"], fx("logreg_allrefs_plus_det"),
                                       True),
    }


def setting_kwargs(E, setup, variant, fixed_epoch=10, fp_k=0, select_metric="mcc", random_state=0):
    """(eval row name, keyword arguments of their _evaluate_one_setting without splits), or None if the variant
    needs all four references and one is missing (§13.7 item 3: never replaced by No Ref)."""
    row, names, fixed, multi = variant_table(E, fixed_epoch)[variant]
    if multi and not setup.have_all:
        return None
    return row, dict(y=setup.y, epochs=setup.epochs, score_map=setup.score_map, score_names=names, fp_k=fp_k,
                     select_metric=select_metric, random_state=random_state, fixed_condition=fixed,
                     custom_logreg_mats=setup.mats if multi else None,
                     custom_logreg_X=setup.X_all if multi else None)


# ================================================================ one injected split through their code

def _logreg_X(E, det, j, score_map, mats, X_all):
    # same resolution order as the closure inside their _evaluate_one_setting
    if X_all is not None and det in X_all:
        return np.asarray(X_all[det], dtype=float)
    if mats is not None and det in mats:
        m = mats.get(det) or []
        return np.vstack([x[:, j].astype(float) for x in m]).T if m else None
    feats = E.LOGREG_DETECTORS.get(det) or []
    if not feats or any(f not in score_map for f in feats):
        return None
    return np.vstack([score_map[f][:, j].astype(float) for f in feats]).T


def kind_of(E, det):
    return "thr2" if det in E.THR2_DETECTORS else "logreg" if det in E.LOGREG_DETECTORS else "score"


def finite_rows(E, det, epoch, epochs, idx, kw):
    """Finite-input mask over idx as their code computes it for (det, epoch); raw score for single scores."""
    j = epochs.index(epoch) if epoch in epochs else -1
    sm = kw["score_map"]
    k = kind_of(E, det)
    if k == "thr2":
        v1, v2 = E.THR2_DETECTORS[det]
        if v1 not in sm or v2 not in sm:
            return np.zeros(len(idx), bool), None
        return np.isfinite(sm[v1][:, j][idx]) & np.isfinite(sm[v2][:, j][idx]), None
    if k == "logreg":
        X = _logreg_X(E, det, j, sm, kw["custom_logreg_mats"], kw["custom_logreg_X"])
        return (np.zeros(len(idx), bool) if X is None else np.isfinite(X[idx]).all(axis=1)), None
    if det not in sm:
        return np.zeros(len(idx), bool), None
    raw = sm[det][:, j].astype(float)[idx]
    return np.isfinite(raw), raw


def skip_reason(E, kw, epochs, calib, test):
    """Why their _evaluate_one_setting skipped an injected split."""
    y = kw["y"]
    if len(np.unique(y[calib])) < 2:
        return "single_class_training"
    fixed = kw.get("fixed_condition")
    conds = [(fixed[0], fixed[1])] if fixed else [(s, e) for s in kw["score_names"] for e in epochs]
    if any(finite_rows(E, s, e, epochs, test, kw)[0].sum() < 2 for s, e in conds):
        return "lt2_finite_test"
    return "no_condition_or_lt8_finite_training"


def score_split(E, setup, kw, calib, test):
    """Their _evaluate_one_setting on one split; test scores and predictions mapped back to test positions."""
    calib, test = np.asarray(calib, dtype=int), np.asarray(test, dtype=int)
    summ, pooled = E._evaluate_one_setting(splits=[(calib, test)], **kw)
    n = len(test)
    out = dict(score=np.full(n, np.nan), pred=np.full(n, np.nan), used=np.zeros(n, bool), tau=np.nan,
               chosen=None, epoch=None, kind=None, sign=np.nan, reason=None, summ=summ, pooled=pooled)
    if summ["n_splits_used"] == 0:
        out["reason"] = skip_reason(E, kw, setup.epochs, calib, test)
        return out
    cond = summ["cond"]
    mask, raw = finite_rows(E, cond["score"], cond["epoch"], setup.epochs, test, kw)
    s_t, p_t = pooled["scores"], pooled["pred"]
    assert mask.sum() == len(s_t) and np.array_equal(kw["y"][test][mask], pooled["y"]), "test-row mapping"
    out["score"][mask], out["pred"][mask], out["used"] = s_t, p_t, mask
    out.update(tau=float(cond["tau_median"]), chosen=cond["score"], epoch=int(cond["epoch"]),
               kind=kind_of(E, cond["score"]))
    if raw is not None and len(s_t):
        out["sign"] = 1.0 if np.allclose(raw[mask], s_t) else -1.0 if np.allclose(-raw[mask], s_t) else np.nan
    return out


def calib_extras(E, setup, kw, calib, res, fp_k=0, cf_folds=5, cf_seed=0):
    """For a used split: the clean calibration dataset(s) that set tau (in-sample, via their fixed-condition mode on
    (calib, calib)), and the cross-fitted tau of §13.7 item 14: 5 folds of their family units within the calibration
    set (seed 0), the chosen (detector, epoch) refitted on 4 folds and scored on the 5th by their fixed-condition
    mode, tau = their FP-k threshold on the out-of-fold clean scores. Test predictions keep the full-calibration fit."""
    calib = np.asarray(calib, dtype=int)
    y = kw["y"]
    fixed = (res["chosen"], res["epoch"], res["kind"])
    kwf = dict(kw, fixed_condition=fixed)
    ins = score_split(E, setup, kwf, calib, calib)
    tau_ds = None
    if ins["reason"] is None and res["kind"] != "thr2":
        assert np.isclose(ins["tau"], res["tau"]), "in-sample tau reconstruction"
        clean = (y[calib] == 0) & np.isfinite(ins["score"])
        tau_ds = ";".join(setup.datasets[i] for i in calib[clean & (ins["score"] == res["tau"])])
    # cross-fitted tau
    if res["kind"] == "score":                      # no fitted parameter: out-of-fold == in-sample
        return dict(tau_dataset=tau_ds, tau_cf=res["tau"], n_oof_missing=0)
    names = [setup.datasets[i] for i in calib]
    units, _ = E._build_units(names, y[calib], "family", None)
    order = np.random.default_rng(cf_seed).permutation(len(units))
    fold = np.empty(len(calib), dtype=int)
    for p, u in enumerate(order):
        fold[units[u]] = p % cf_folds
    oof = np.full(len(calib), np.nan)
    for f in range(cf_folds):
        held = fold == f
        if not held.any():
            continue
        r = score_split(E, setup, kwf, calib[~held], calib[held])
        if r["reason"] is None:
            oof[held] = r["score"]
    clean = (y[calib] == 0)
    tau_cf = float(E._select_tau_by_fp_k(oof[clean & np.isfinite(oof)], int(fp_k)))
    ins_ok = np.isfinite(ins["score"]) if ins["reason"] is None else np.ones(len(calib), bool)
    return dict(tau_dataset=tau_ds, tau_cf=tau_cf, n_oof_missing=int((ins_ok & ~np.isfinite(oof)).sum()))


# ================================================================ 1. their repeated splits

def repeated_splits(E, setup, variants=VARIANTS, n_repeats=30, random_state=0, clean_calib_frac=0.8,
                    leaked_calib_ratio=1.0, group_split="family", fp_k=0, select_metric="mcc", fixed_epoch=10,
                    selfcheck=True, crossfit=True, cf_folds=5, cf_seed=0):
    """Returns (manifest DataFrame, oof DataFrame, metric rows, checks). One _evaluate_one_setting call per split;
    with selfcheck, one more call with all splits (as their main()) must reproduce the per-split metrics and the
    pooled arrays exactly."""
    y, datasets = setup.y, setup.datasets
    split_kw = dict(y=y, datasets=datasets, clean_calib_frac=clean_calib_frac, leaked_calib_ratio=leaked_calib_ratio,
                    group_split=group_split, group_map=None)
    splits = E._make_repeated_splits(n_repeats=n_repeats, random_state=random_state, **split_kw)
    per_rep = []                                   # the same splits one repeat at a time, to know the repeat index
    for r in range(n_repeats):
        s = E._make_repeated_splits(n_repeats=1, random_state=random_state + 10007 * r, **split_kw)
        if s:
            per_rep.append((r, s[0]))
    assert len(per_rep) == len(splits) and all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                                               for (_, a), b in zip(per_rep, splits))
    base = dict(labels=setup.labels, candidate=setup.cand)
    manifest = [dict(base, split=k, repeat=r, seed=random_state + 10007 * r, role=role, dataset=datasets[i],
                     unit=setup.unit[i], cluster=setup.cluster[i], y=int(y[i]))
                for k, (r, (calib, test)) in enumerate(per_rep) for role, idx in (("calib", calib), ("test", test))
                for i in idx]
    oof, metric_rows, checks = [], [], {"selfcheck_all_splits_equal": {}, "variants_not_evaluable": []}
    for v in variants:
        st = setting_kwargs(E, setup, v, fixed_epoch, fp_k, select_metric, random_state)
        if st is None:
            checks["variants_not_evaluable"].append(v)
            continue
        row_name, kw = st
        per_split = {m: [] for m in METRICS}
        py, ps, pp, pcf = [], [], [], []
        for k, (r, (calib, test)) in enumerate(per_rep):
            res = score_split(E, setup, kw, calib, test)
            common = dict(base, variant=v, eval_row=row_name, split=k, repeat=r)
            if res["reason"] is not None:
                oof += [dict(common, dataset=datasets[i], unit=setup.unit[i], y=int(y[i]), used=False,
                             skip_reason=res["reason"]) for i in test]
                continue
            for m in METRICS:
                per_split[m] += res["summ"]["metrics"][m]
            ex = calib_extras(E, setup, kw, calib, res, fp_k, cf_folds, cf_seed) if crossfit else {}
            for q, i in enumerate(test):
                ok = bool(res["used"][q])
                pred_cf = int(res["score"][q] > ex["tau_cf"]) if ok and crossfit else np.nan
                oof.append(dict(common, dataset=datasets[i], unit=setup.unit[i], y=int(y[i]), used=ok,
                                score=res["score"][q], pred=res["pred"][q], tau=res["tau"], chosen=res["chosen"],
                                epoch=res["epoch"], kind=res["kind"], sign=res["sign"], pred_cf=pred_cf, **ex))
                if ok and crossfit:
                    pcf.append(pred_cf)
            py += res["pooled"]["y"].tolist(); ps += res["pooled"]["scores"].tolist()
            pp += res["pooled"]["pred"].tolist()
        if selfcheck:
            sa, pa = E._evaluate_one_setting(splits=splits, **kw)
            ok = all(_same(sa["metrics"][m], per_split[m]) for m in METRICS) and _same(pa["scores"], ps) \
                and _same(pa["y"], py) and _same(pa["pred"], pp)
            checks["selfcheck_all_splits_equal"][v] = ok
            assert ok, f"per-split calls do not reproduce their all-splits call: {setup.cand} {v}"
        py, ps, pp = np.asarray(py, int), np.asarray(ps, float), np.asarray(pp, int)
        row = dict(base, variant=v, eval_row=row_name, n_datasets=len(datasets), n_pos=int(y.sum()),
                   n_splits=len(per_rep), n_splits_used=len(per_split["mcc"]),
                   fp_test=int(np.sum((py == 0) & (pp == 1))), clean_test=int(np.sum(py == 0)))
        for m in METRICS:
            mean, sd, n = E._safe_mean_std(per_split[m])
            row.update({f"{m}_mean": mean, f"{m}_std": sd, f"{m}_n": n})
        if len(py) >= 2:
            row.update(auroc_pooled=E._safe_auroc(py, ps), auprc_pooled=E._safe_auprc(py, ps),
                       macro_f1_pooled=E._safe_macro_f1(py, pp), mcc_pooled=E._safe_mcc(py, pp),
                       balanced_acc_pooled=E._safe_balanced_acc(py, pp))
            if crossfit and len(pcf) == len(py):
                pc = np.asarray(pcf, int)
                row.update(macro_f1_cf_pooled=E._safe_macro_f1(py, pc), mcc_cf_pooled=E._safe_mcc(py, pc),
                           balanced_acc_cf_pooled=E._safe_balanced_acc(py, pc),
                           fp_test_cf=int(np.sum((py == 0) & (pc == 1))))
        metric_rows.append(row)
    return pd.DataFrame(manifest), pd.DataFrame(oof), metric_rows, checks


def _same(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def macro_rows(E, metric_rows):
    """Their MACRO row: per candidate pooled over splits, then mean +/- sd over candidates."""
    df = pd.DataFrame(metric_rows)
    out = []
    for (lab, v), g in df.groupby(["labels", "variant"], sort=False):
        g = g[g["mcc_pooled"].notna()] if "mcc_pooled" in g else g.iloc[:0]
        row = dict(labels=lab, candidate="MACRO", variant=v, eval_row=g["eval_row"].iloc[0] if len(g) else None,
                   n_candidates=len(g), fp_test=int(g.fp_test.sum()), clean_test=int(g.clean_test.sum()))
        for m in METRICS:
            mean, sd, _ = E._safe_mean_std(g[f"{m}_pooled"].tolist())
            row.update({f"{m}_pooled": mean, f"{m}_pooled_sd": sd})
        out.append(row)
    return out


# ================================================================ 2. leave-pair-out at unit level

def unit_labels(setup, y=None):
    y = setup.y if y is None else y
    lab = {}
    for u in sorted(set(setup.unit)):
        v = set(y[setup.unit == u].tolist())
        if len(v) != 1:
            raise ValueError(f"unit {u} has mixed labels")
        lab[u] = v.pop()
    return lab


def all_pairs(setup, y=None):
    lab = unit_labels(setup, y)
    return [(s, u) for s in sorted(k for k, v in lab.items() if v == 1) for u in sorted(k for k, v in lab.items()
                                                                                         if v == 0)]


def cap_training(setup, y, train, seed):
    """1:1 cap, their calibration rule: positive units of the training set in sorted order, shuffled with
    default_rng(seed); added until positive datasets >= clean datasets (their `calib_leaked >= target` stop)."""
    n_clean = int(np.sum(train & (y == 0)))
    pos_units = sorted(set(setup.unit[train & (y == 1)]))
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_units)
    keep, n = [], 0
    for u in pos_units:
        keep.append(u)
        n += int(np.sum(train & (y == 1) & (setup.unit == u)))
        if n >= n_clean:
            break
    return train & ((y == 0) | np.isin(setup.unit, keep))


def lpo_pair(E, setup, kw, seen, unseen, holdout="unit", cap=True, cap_draws=20, y=None):
    """One (seen unit, unseen unit) pair. Returns a dict with K = 1[s_seen > s_unseen] + 0.5 tie, averaged over cap
    draws (and, for holdout=family, over the pair's family sub-pairs); unit score = mean of the member datasets'
    scores within one fit."""
    y = setup.y if y is None else y
    kw = dict(kw, y=y)
    idx = np.arange(len(y))
    in_s, in_u = setup.unit == seen, setup.unit == unseen
    if holdout == "family":
        subs = [(setup.family == f, setup.family == g) for f in sorted(set(setup.family[in_s]))
                for g in sorted(set(setup.family[in_u]))]
        subs = [(a, b, a | b) for a, b in subs]
    elif holdout == "unit":
        subs = [(in_s, in_u, in_s | in_u)]
    elif holdout == "cluster":
        subs = [(in_s, in_u, np.isin(setup.cluster, [setup.cluster[in_s][0], setup.cluster[in_u][0]]))]
    else:
        raise ValueError(holdout)
    sub_k, s_s, s_u, reasons, chosen, n_fits, capped = [], [], [], [], [], 0, False
    n_tr_pos = n_tr_clean = None
    for a, b, remove in subs:
        test = a | b
        train = ~remove
        n_pos, n_clean = int(np.sum(train & (y == 1))), int(np.sum(train & (y == 0)))
        if n_tr_pos is None:
            n_tr_pos, n_tr_clean = n_pos, n_clean
        draws = [cap_training(setup, y, train, d) for d in range(cap_draws)] if cap and n_pos > n_clean else [train]
        capped |= cap and n_pos > n_clean
        ks = []
        for tr in draws:
            n_fits += 1
            t_idx = idx[test]
            res = score_split(E, setup, kw, idx[tr], t_idx)
            if res["reason"] is not None:
                reasons.append(res["reason"])
                continue
            sa, sb = res["score"][a[t_idx]], res["score"][b[t_idx]]
            sa, sb = sa[np.isfinite(sa)], sb[np.isfinite(sb)]
            if len(sa) == 0 or len(sb) == 0:
                reasons.append("no_finite_test_row_" + ("seen" if len(sa) == 0 else "unseen"))
                continue
            ma, mb = float(sa.mean()), float(sb.mean())
            ks.append(float(ma > mb) + 0.5 * float(ma == mb))
            s_s.append(ma); s_u.append(mb); chosen.append((res["chosen"], res["epoch"]))
        if ks:
            sub_k.append(float(np.mean(ks)))
    mode = Counter(chosen).most_common(1)[0][0] if chosen else (None, None)
    return dict(seen_unit=seen, unseen_unit=unseen, K=float(np.mean(sub_k)) if sub_k else np.nan,
                n_draws=len(chosen), n_fits=n_fits, n_subpairs=len(subs), n_subpairs_used=len(sub_k),
                capped=capped, n_train_pos=n_tr_pos, n_train_clean=n_tr_clean,
                s_seen=float(np.mean(s_s)) if s_s else np.nan, s_unseen=float(np.mean(s_u)) if s_u else np.nan,
                chosen=mode[0], epoch=mode[1],
                dropped_reason=None if sub_k else Counter(reasons).most_common(1)[0][0],
                fit_failures=";".join(f"{k}:{v}" for k, v in Counter(reasons).items()) or None)


# ---- process pool: workers import their module themselves and receive the candidate's arrays once

_W = {}


def _init_worker(code_dir, setup, kw, opts):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    _W.update(E=import_theirs(code_dir), setup=setup, kw=kw, opts=opts)


def _job(job):
    tag, seen, unseen, y = job
    o = _W["opts"]
    r = lpo_pair(_W["E"], _W["setup"], _W["kw"], seen, unseen, o["holdout"], o["cap"], o["cap_draws"], y)
    r["job"] = tag
    return r


def run_pairs(E, setup, kw, jobs, holdout, cap, cap_draws, n_jobs=None):
    opts = dict(holdout=holdout, cap=cap, cap_draws=cap_draws)
    n_jobs = n_jobs or os.cpu_count() or 1
    if n_jobs == 1 or len(jobs) < 2:
        _W.update(E=E, setup=setup, kw=kw, opts=opts)
        return [_job(j) for j in jobs]
    code_dir = str(Path(E.__file__).resolve().parent)
    with mp.get_context("spawn").Pool(n_jobs, initializer=_init_worker, initargs=(code_dir, setup, kw, opts)) as p:
        return list(p.imap_unordered(_job, jobs, chunksize=max(1, len(jobs) // (n_jobs * 8))))


def lpo_scores(E, setup, variant, option="primary", pairs=None, max_pairs=None, pair_seed=0, cap_draws=20,
               n_jobs=None, fixed_epoch=10, fp_k=0, select_metric="mcc", random_state=0):
    """Leave-pair-out table (one row per unit pair) and a runtime dict. option: primary (unit holdout, 1:1 cap
    where it binds), uncapped, cluster (remove both units' source clusters), family (their family units; K averaged
    over the pair's family sub-pairs). max_pairs subsamples pairs (tests)."""
    holdout, cap = OPTIONS[option]
    st = setting_kwargs(E, setup, variant, fixed_epoch, fp_k, select_metric, random_state)
    base = dict(model=setup.cand, labels=setup.labels, variant=variant, option=option)
    if st is None:
        return pd.DataFrame([dict(base, dropped_reason="variant_not_evaluable")]), dict(base, wall_s=0.0)
    pairs = all_pairs(setup) if pairs is None else list(pairs)
    if max_pairs is not None and max_pairs < len(pairs):
        pick = np.random.default_rng(pair_seed).choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[i] for i in sorted(pick)]
    t0 = time.time()
    rows = run_pairs(E, setup, st[1], [(0, s, u, None) for s, u in pairs], holdout, cap, cap_draws, n_jobs)
    wall = time.time() - t0
    df = pd.DataFrame([dict(base, **{k: v for k, v in r.items() if k != "job"}) for r in rows])
    df = df.sort_values(["seen_unit", "unseen_unit"]).reset_index(drop=True)
    rt = dict(base, n_pairs=len(pairs), n_dropped=int(df.dropped_reason.notna().sum()), n_fits=int(df.n_fits.sum()),
              n_capped=int(df.capped.sum()), wall_s=round(wall, 2), n_jobs=n_jobs or os.cpu_count(),
              auroc=lpo_auroc(df))
    return df, rt


def lpo_auroc(df):
    k = df["K"].to_numpy(dtype=float)
    return float(np.nanmean(k)) if np.isfinite(k).any() else np.nan


# ================================================================ 3. permutation null

def permutation_null(E, setup, variant, n_perm=200, n_pairs=150, seed=0, option="primary", cap_draws=20, n_jobs=None,
                     fixed_epoch=10, fp_k=0, select_metric="mcc", random_state=0):
    """Unit labels permuted (number of positive units kept), n_pairs random (seen, unseen) pairs per permutation
    drawn without replacement, LPO refitted under the permuted labels. Returns (one row per permutation with its
    AUROC, long pair table, runtime)."""
    holdout, cap = OPTIONS[option]
    st = setting_kwargs(E, setup, variant, fixed_epoch, fp_k, select_metric, random_state)
    if st is None:
        raise SystemExit(f"{variant} not evaluable for {setup.cand}")
    lab = unit_labels(setup)
    units = sorted(lab)
    ul = np.asarray([lab[u] for u in units])
    rng = np.random.default_rng(seed)
    jobs = []
    for p in range(n_perm):
        perm = dict(zip(units, rng.permutation(ul)))
        yp = np.asarray([perm[u] for u in setup.unit], dtype=int)
        pr = all_pairs(setup, yp)
        pick = rng.choice(len(pr), size=min(n_pairs, len(pr)), replace=False)
        jobs += [(p, pr[i][0], pr[i][1], yp) for i in sorted(pick)]
    t0 = time.time()
    rows = run_pairs(E, setup, st[1], jobs, holdout, cap, cap_draws, n_jobs)
    wall = time.time() - t0
    long = pd.DataFrame([dict(model=setup.cand, labels=setup.labels, variant=variant, option=option, perm=r.pop("job"),
                              **r) for r in rows]).sort_values(["perm", "seen_unit", "unseen_unit"])
    per = long.groupby("perm").agg(auroc=("K", "mean"), n_pairs_used=("K", "count")).reset_index()
    rt = dict(model=setup.cand, labels=setup.labels, variant=variant, option=option, n_perm=n_perm,
              n_fits=int(long.n_fits.sum()), wall_s=round(wall, 2), null_mean=float(per.auroc.mean()),
              null_sd=float(per.auroc.std(ddof=1)) if len(per) > 1 else np.nan)
    return per, long.reset_index(drop=True), rt


# ================================================================ 4. self-check on synthetic data

def make_synthetic(out, strength=1.0, seed=1, signal="L1", pool_csv=None):
    """Fake probe outputs in their layout for the real pool's 137 dataset names (their probe order) plus one dataset
    below min_samples. Candidates' summary is_leaked = the pool *_code columns (their labels). Seen datasets (by
    `signal`: L1 codes or L2 doc labels, '?' as unseen) learn faster and start lower, by `strength` (0 = no signal).
    Quirks: a NaN epoch (TiRex), a dataset VisionTS skipped, a dataset with NaN epoch-0 loss (TimesFM)."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    pool = read_pool(pool_csv)
    names = TA.their_order() + ["toy_excluded"]
    row = {r.code_name: r for r in pool.itertuples()}
    unit = {n: TA.unit_of(row[n].name) if n in row else n for n in names}
    ueff = {u: rng.uniform(0.3, 1.5) for u in sorted(set(unit.values()))}
    diff = {n: ueff[unit[n]] * rng.uniform(0.85, 1.15) for n in names}
    single = [n for n in names if n.startswith("pretrain/") and list(unit.values()).count(unit[n]) == 1]
    vis_skip, tf_nan = single[0], single[1]
    cands = {"chronos_sft": ("Chronos", "chronos"), "tirex_sft": ("TiRex", "tirex"),
             "timesfm2p0_sft": ("TimesFM2.0", "timesfm")}
    refs = {"scratch_cnn_sft": "ScratchCNN", "scratch_transformer_sft": "ScratchTransformer", "stat_sft": "Stat",
            "visionts_sft": "VisionTS"}

    def write(base, model, leaked, sig, kind):
        summ, ep = [], []
        for n in names:
            if model == "VisionTS" and n == vis_skip:
                continue
            lk, sg = n in leaked, (n in sig) and kind == "cand"
            k = strength if sg else 0.0
            l0 = diff[n] * (1 - 0.2 * k) * rng.uniform(0.9, 1.1)
            rate = 0.0 if model == "Stat" else (0.12 + 0.13 * k if kind == "cand" else 0.15)
            loss = [l0 * np.exp(-rate * e * rng.uniform(0.7, 1.3)) for e in range(11)]
            if model == "TiRex" and n == "m4_yearly":
                loss[5] = np.nan
            if model == "TimesFM2.0" and n == tf_nan:
                loss[0] = np.nan
            ws = [0.0] + [0.0 if model == "Stat" else e * rng.uniform(0.5, 1.5) * (1 - 0.4 * k) for e in range(1, 11)]
            gn = [0.0] + [0.0 if model == "Stat" else rng.uniform(0.2, 2.0) for _ in range(10)]
            for e in range(11):
                ep.append(dict(dataset=n, model_name=model, is_leaked=lk, epoch=e, loss=loss[e], grad_norm=gn[e],
                               weight_shift=ws[e]))
            summ.append(dict(dataset=n, model_name=model, is_leaked=lk, num_samples=25 if n == "toy_excluded" else 50,
                             initial_loss=loss[0], final_loss=loss[-1], loss_decrease_rate=0.0, aulc=0.0,
                             first_batch_grad_norm=gn[1], total_weight_shift=ws[-1]))
        (out / base).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summ).to_csv(out / base / "summary.csv", index=False)
        pd.DataFrame(ep).to_csv(out / base / "epoch_metrics.csv", index=False)

    for base, (model, c) in cands.items():
        leaked = {n for n in names if n in row and getattr(row[n], CODE_COL[c]) == "Y"}
        col = CODE_COL[c] if signal == "L1" else DOC_COL[c]
        sig = {n for n in names if n in row and getattr(row[n], col) == "Y"}
        write(base, model, leaked, sig, "cand")
    for base, model in refs.items():
        write(base, model, set(), set(), "ref")
    return out


def run_their_cli(code_dir, results_root, out_csv, fixed=None, candidates=("chronos", "tirex", "timesfm")):
    """Their evaluator's CLI with every default written out (§13.3)."""
    code_dir, results_root = Path(code_dir).resolve(), Path(results_root).resolve()
    out_csv = Path(out_csv).resolve()
    cmd = [sys.executable, str(code_dir / "sft_audit_eval.py"), "--results_root", str(results_root),
           "--candidates", *candidates, "--min_samples", "30", "--n_repeats", "30", "--random_state", "0",
           "--clean_calib_frac", "0.8", "--leaked_calib_ratio", "1.0", "--rule", "S0", "--fp_mode", "fp_k",
           "--select_metric", "mcc", "--group_split", "family", "--out_csv", str(out_csv)]
    if fixed:
        cmd += ["--fixed_condition", fixed]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(code_dir))
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    return Path(out_csv).with_name(Path(out_csv).stem + "_full.csv")


CLI_RUNS = {"default": None, "fix_noref": "logreg_all@e10", "fix_allref": "logreg_allrefs_only@e10",
            "fix_allref_det": "logreg_allrefs_plus_det@e10"}
VARIANT_RUN = {"noref": ("default", "none"), "allref": ("default", "ALL_REFS"),
               "allref_det": ("default", "ALL_REFS+DET"), "noref_e10": ("fix_noref", "none"),
               "allref_e10": ("fix_allref", "ALL_REFS"), "allref_det_e10": ("fix_allref_det", "ALL_REFS+DET")}


def compare_with_cli(E, met, cli_full):
    """Harness metric rows vs their CLI tables: per candidate the split means of AUROC/AUPRC/MCC/Macro-F1/
    balanced accuracy, n_splits_used, FP and clean counts on test; MACRO AUROC/MCC (their 3 printed decimals).
    Per-split scores are checked exactly inside repeated_splits (one all-splits call of their function)."""
    names = {k: E.CANDIDATES[k].model_name for k in MODEL_TAG}
    diffs, n = [], 0
    for v, (run, row) in VARIANT_RUN.items():
        t = pd.read_csv(cli_full[run])
        for key, cname in names.items():
            a = t[(t.candidate == cname) & (t.reference == row)]
            h = met[(met.candidate == key) & (met.variant == v)]
            if len(a) == 0 or len(h) == 0:
                if len(a) != len(h):
                    diffs.append((v, key, "row missing", len(a), len(h)))
                continue
            a, h = a.iloc[0], h.iloc[0]
            for m, col in [("auroc", "AUROC"), ("auprc", "AUPRC"), ("mcc", "MCC"), ("macro_f1", "Macro-F1"),
                           ("balanced_acc", "BalancedAcc")]:
                n += 1
                if not np.isclose(a[f"{col}_mean"], h[f"{m}_mean"], equal_nan=True, rtol=1e-12, atol=1e-12):
                    diffs.append((v, key, m, a[f"{col}_mean"], h[f"{m}_mean"]))
            for c1, c2 in [("n_splits_used", "n_splits_used"), ("fp_test", "fp_test"), ("clean_test", "clean_test")]:
                n += 1
                if int(a[c1]) != int(h[c2]):
                    diffs.append((v, key, c1, a[c1], h[c2]))
        r = t[(t.candidate == "MACRO") & (t.reference == row)]
        hm = met[(met.candidate == "MACRO") & (met.variant == v)]
        if len(r) and len(hm):
            for m, col in [("auroc", "AUROC"), ("mcc", "MCC")]:
                n += 1
                theirs = float(str(r.iloc[0][col]).split("+/-")[0])
                if abs(theirs - hm.iloc[0][f"{m}_pooled"]) > 5.0001e-4:
                    diffs.append((v, "MACRO", m, r.iloc[0][col], hm.iloc[0][f"{m}_pooled"]))
    return n, diffs


def relabelled_root(src, dst, labels, pool_csv=None):
    """A results root whose candidate summary.csv carries `labels` (uncertain rows removed) — for checking the
    harness's L2 path against their CLI. epoch_metrics.csv and the references are linked unchanged."""
    src, dst = Path(src), Path(dst)
    pool = read_pool(pool_csv)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for d in src.iterdir():
        if d.is_dir():
            (dst / d.name).mkdir()
            for f in d.iterdir():
                (dst / d.name / f.name).symlink_to(f.resolve())
    for key, base in [("chronos", "chronos_sft"), ("tirex", "tirex_sft"), ("timesfm", "timesfm2p0_sft")]:
        lm = label_map(labels, key, pool)
        s = pd.read_csv(src / base / "summary.csv")
        s = s[[lm.get(d, 0) is not None for d in s.dataset]].copy()
        s["is_leaked"] = [bool(lm.get(d, 0)) for d in s.dataset]
        (dst / base / "summary.csv").unlink()
        s.to_csv(dst / base / "summary.csv", index=False)
    return dst


def manual_lpo_pair(setup, seen, unseen, variant, cap_draws=20, pool_csv=None, random_state=0):
    """Independent refit of one LPO pair for allref_det / allref_det_e10 (logistic regression only): own unit
    mapping (pool csv by name), own cap draw, own sklearn pipeline, own FP-0 tau and MCC selection (rank: MCC, TPR,
    AUROC, -tau; first wins). Inputs are their feature matrices (setup.mats), checked separately against their CLI."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import matthews_corrcoef, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pool = read_pool(pool_csv)
    c2n = dict(zip(pool.code_name, pool.name))
    unit = np.asarray([TA.unit_of(c2n[d]) for d in setup.datasets])
    y = setup.y
    test = np.flatnonzero((unit == seen) | (unit == unseen))
    train = np.ones(len(y), bool)
    train[test] = False
    draws = [np.flatnonzero(train)]
    n_pos, n_clean = int(y[train].sum()), int((y[train] == 0).sum())
    if n_pos > n_clean:
        draws = []
        for d in range(cap_draws):
            units = sorted({unit[i] for i in np.flatnonzero(train) if y[i] == 1})
            np.random.default_rng(d).shuffle(units)
            keep, n = [], 0
            for u in units:
                keep.append(u)
                n += int(sum(1 for i in np.flatnonzero(train) if unit[i] == u))
                if n >= n_clean:
                    break
            draws.append(np.asarray([i for i in np.flatnonzero(train) if y[i] == 0 or unit[i] in keep]))
    feats = setup.mats["logreg_allrefs_plus_det"]
    epochs = [10] if variant.endswith("_e10") else setup.epochs

    def fit(Xa, ya, Xb, e):
        p = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(solver="liblinear", class_weight="balanced",
                                                                       random_state=random_state + 1009 * max(0, e),
                                                                       max_iter=1000))]).fit(Xa, ya)
        return p.predict_proba(Xb)[:, list(p.classes_).index(1)]

    ks, ss, su = [], [], []
    for tr in draws:
        best, best_rank = None, None
        for e in epochs:
            X = np.column_stack([m[:, setup.epochs.index(e)] for m in feats])
            c = tr[np.isfinite(X[tr]).all(1)]
            s_c = fit(X[c], y[c], X[c], e)
            tau = s_c[y[c] == 0].max()
            pred = (s_c > tau).astype(int)
            tpr = pred[y[c] == 1].mean()
            rank = (matthews_corrcoef(y[c], pred), tpr, roc_auc_score(y[c], s_c), -tau)
            if best_rank is None or rank > best_rank:
                best_rank, best = rank, (e, X, c)
        e, X, c = best
        t = test[np.isfinite(X[test]).all(1)]
        s_t = fit(X[c], y[c], X[t], e)
        a, b = s_t[unit[t] == seen].mean(), s_t[unit[t] == unseen].mean()
        ks.append(float(a > b) + 0.5 * float(a == b)); ss.append(a); su.append(b)
    return dict(K=float(np.mean(ks)), s_seen=float(np.mean(ss)), s_unseen=float(np.mean(su)), n_draws=len(draws))


def selfcheck(code_dir, out, n_jobs=None, n_perm=20, n_pairs=30, cli=True, real_root=None, log=print):
    """(a) harness == their CLI on synthetic data (L1, and L2 via a relabelled summary), optionally on real outputs;
    (b) LPO pairs == manual independent refit; (c) null centres near 0.5 and real-label LPO AUROC is high on a
    strong-signal set (and near 0.5 on a no-signal set). Returns a report dict with ok flags."""
    E = import_theirs(code_dir)
    out = Path(out)
    rep = {}
    strong = make_synthetic(out / "strong", 1.0, seed=1)
    null = make_synthetic(out / "nosignal", 0.0, seed=2)
    # (a)
    roots = [("synthetic_L1", strong, strong, "L1"),
             ("synthetic_L2", strong, relabelled_root(strong, out / "strong_L2_relabelled", "L2"), "L2")]
    if real_root:
        roots.append(("real_L1", Path(real_root), Path(real_root), "L1"))
    for name, root, cli_root, labels in (roots if cli else []):
        t0 = time.time()
        met = []
        for c in MODEL_TAG:
            s = load_candidate(E, root, c, labels)
            met += repeated_splits(E, s, crossfit=False)[2]
        met = pd.DataFrame(met + macro_rows(E, met))
        cli_full = {run: run_their_cli(code_dir, cli_root, out / f"cli_{name}_{run}.csv", fx)
                    for run, fx in CLI_RUNS.items()}
        n, diffs = compare_with_cli(E, met, cli_full)
        rep[f"a_{name}"] = dict(ok=not diffs, n_compared=n, diffs=diffs[:20], seconds=round(time.time() - t0, 1))
        log(f"(a) {name}: {n} numbers compared, {len(diffs)} differ ({time.time() - t0:.0f}s)")
    # (b)
    rows = []
    for cand, labels, variant in [("chronos", "L1", "allref_det"), ("timesfm", "L2", "allref_det"),
                                  ("timesfm", "L2", "allref_det_e10"), ("tirex", "L1", "allref_det_e10")]:
        s = load_candidate(E, strong, cand, labels)
        kw = setting_kwargs(E, s, variant)[1]
        pr = all_pairs(s)
        for seen, unseen in [pr[i] for i in np.random.default_rng(3).choice(len(pr), 2, replace=False)]:
            h = lpo_pair(E, s, kw, seen, unseen)
            m = manual_lpo_pair(s, seen, unseen, variant)
            ok = np.isclose(h["K"], m["K"]) and np.isclose(h["s_seen"], m["s_seen"]) and \
                np.isclose(h["s_unseen"], m["s_unseen"]) and h["n_draws"] == m["n_draws"]
            rows.append(dict(cand=cand, labels=labels, variant=variant, seen=seen, unseen=unseen, capped=h["capped"],
                             K=h["K"], K_manual=m["K"], s_seen=h["s_seen"], s_seen_manual=m["s_seen"],
                             n_draws=h["n_draws"], ok=bool(ok)))
    rep["b_manual_pairs"] = dict(ok=all(r["ok"] for r in rows), rows=rows)
    log(f"(b) manual refit: {sum(r['ok'] for r in rows)}/{len(rows)} pairs equal "
        f"(capped: {sum(r['capped'] for r in rows)})")
    # (c)
    for name, root, lo, hi in [("strong", strong, 0.85, 1.0), ("nosignal", null, 0.3, 0.7)]:
        s = load_candidate(E, root, "chronos", "L1")
        df, rt = lpo_scores(E, s, "allref_det_e10", n_jobs=n_jobs)
        per, _, rtn = permutation_null(E, s, "allref_det_e10", n_perm=n_perm, n_pairs=n_pairs, n_jobs=n_jobs)
        a = rt["auroc"]
        ok = lo <= a <= hi and abs(rtn["null_mean"] - 0.5) < 0.1
        rep[f"c_{name}"] = dict(ok=bool(ok), lpo_auroc=a, n_pairs=rt["n_pairs"], n_dropped=rt["n_dropped"],
                                drop_reasons=df.dropped_reason.value_counts().to_dict(), null_mean=rtn["null_mean"],
                                null_sd=rtn["null_sd"], null_q=[float(q) for q in per.auroc.quantile([.025, .975])],
                                seconds=rt["wall_s"] + rtn["wall_s"])
        log(f"(c) {name}: LPO AUROC {a:.3f} on {rt['n_pairs']} pairs ({rt['n_dropped']} dropped); null mean "
            f"{rtn['null_mean']:.3f} sd {rtn['null_sd']:.3f} over {n_perm} perms x {n_pairs} pairs")
    rep["ok"] = all(v["ok"] for k, v in rep.items() if isinstance(v, dict))
    (out / "selfcheck.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


# ================================================================ CLI

def _args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["splits", "lpo", "null", "selfcheck"])
    ap.add_argument("--code_dir", required=True, help="folder with their sft_audit_eval.py and path_config.py")
    ap.add_argument("--results_root", help="folder with <probe>_sft/{summary,epoch_metrics}.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", nargs="+", default=list(MODEL_TAG))
    ap.add_argument("--labels", nargs="+", default=["L1", "L2"], help="L1, L2, L2_q1, L2_q0, or a CSV")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--options", nargs="+", default=["primary"], choices=list(OPTIONS))
    ap.add_argument("--pool_csv", default=None)
    ap.add_argument("--clusters_csv", default=None)
    ap.add_argument("--min_samples", type=int, default=30)
    ap.add_argument("--fixed_epoch", type=int, default=10)
    ap.add_argument("--cap_draws", type=int, default=20)
    ap.add_argument("--max_pairs", type=int, default=None, help="subsample pairs (tests only)")
    ap.add_argument("--n_perm", type=int, default=None, help="null: 200; selfcheck: 20")
    ap.add_argument("--n_pairs", type=int, default=None, help="null: 150; selfcheck: 30")
    ap.add_argument("--n_jobs", type=int, default=None)
    ap.add_argument("--no_crossfit", action="store_true")
    ap.add_argument("--no_cli", action="store_true", help="selfcheck: skip the comparison with their CLI")
    ap.add_argument("--real_root", default=None, help="selfcheck: also compare with their CLI on these outputs")
    return ap.parse_args(argv)


def main(argv=None):
    a = _args(argv)
    E = import_theirs(a.code_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == "selfcheck":
        rep = selfcheck(a.code_dir, out, a.n_jobs, a.n_perm or 20, a.n_pairs or 30, cli=not a.no_cli,
                        real_root=a.real_root)
        print("SELF-CHECK", "PASSED" if rep["ok"] else "FAILED")
        sys.exit(0 if rep["ok"] else 1)
    variants = a.variants or (VARIANTS if a.mode == "splits" else ["allref_det"])
    tag = lambda lab: lab if lab in ("L1", "L2", "L2_q1", "L2_q0") else Path(lab).stem  # noqa: E731
    setups = [(lab, c, load_candidate(E, a.results_root, c, lab, a.pool_csv, a.clusters_csv, a.min_samples))
              for lab in a.labels for c in a.candidates]
    if a.mode == "splits":
        man, oof, met, checks = [], [], [], {}
        for lab, c, s in setups:
            m, o, r, ch = repeated_splits(E, s, variants, fixed_epoch=a.fixed_epoch, crossfit=not a.no_crossfit)
            man.append(m); oof.append(o); met += r
            checks[f"{tag(lab)}/{c}"] = dict(s.checks, **ch)
            print(f"{lab} {c}: {len(s.datasets)} datasets, {len(set(s.unit))} units, self-check "
                  f"{ch['selfcheck_all_splits_equal']}")
        met += macro_rows(E, met)
        pd.concat(man).to_csv(out / "manifest.csv", index=False)
        pd.concat(oof).to_csv(out / "oof_scores.csv", index=False)
        pd.DataFrame(met).to_csv(out / "metrics.csv", index=False)
        (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    elif a.mode == "lpo":
        tabs, rts = [], []
        for lab, c, s in setups:
            for v in variants:
                for o in a.options:
                    df, rt = lpo_scores(E, s, v, o, max_pairs=a.max_pairs, cap_draws=a.cap_draws, n_jobs=a.n_jobs,
                                        fixed_epoch=a.fixed_epoch)
                    tabs.append(df); rts.append(rt)
                    print(rt)
                    pd.concat(tabs).to_csv(out / "lpo.csv", index=False)
                    pd.DataFrame(rts).to_csv(out / "lpo_runtime.csv", index=False)
    else:
        pers, longs, rts = [], [], []
        for lab, c, s in setups:
            for v in variants:
                for o in a.options:
                    per, long, rt = permutation_null(E, s, v, a.n_perm or 200, a.n_pairs or 150, option=o,
                                                     cap_draws=a.cap_draws,
                                                     n_jobs=a.n_jobs, fixed_epoch=a.fixed_epoch)
                    per.insert(0, "model", c); per.insert(1, "labels", lab); per.insert(2, "variant", v)
                    per.insert(3, "option", o)
                    pers.append(per); longs.append(long); rts.append(rt)
                    print(rt)
                    pd.concat(pers).to_csv(out / "null_auroc.csv", index=False)
                    pd.concat(longs).to_csv(out / "null_pairs.csv", index=False)
                    pd.DataFrame(rts).to_csv(out / "null_runtime.csv", index=False)
    import sklearn
    (out / f"versions_{a.mode}.json").write_text(json.dumps(
        {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
         "python": sys.version.split()[0], "their_module": E.__file__, "args": vars(a)}, indent=1))


if __name__ == "__main__":
    main()
