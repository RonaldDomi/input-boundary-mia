"""PM1 analysis (docs/prefix-mia-plan.md), written 2026-11-05 before any PM1 score existed. Reads outputs/ only.

Step 1 (CPU, needs the full data, so run it on the workspace): per target and method scores for every PM1 output
file, plus the seasonal-naive reference loss on the same windows -> outputs/pm1_analysis/target_scores.parquet and
dataset_scores.csv.
Step 2: the two primary families (F1 detection on E4+Q3, F2 surrogates) and the descriptive tables
-> outputs/pm1_analysis/report.txt (+ CSVs).

    uv run python src/pm1_analysis.py scores      # step 1 (workspace: 128 cores, full data)
    uv run python src/pm1_analysis.py tests       # step 2 (anywhere, reads dataset_scores.csv)
"""

import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec_q import LEVELS9, own_scale, scaled_qloss  # noqa: E402
from prefixes import base_name, is_surrogate  # noqa: E402
from ts_data import ALL_DATASETS, cut, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RES = OUT / "pm1_analysis"
EPS = 1e-4                                   # primary (plan §1); 1e-3 and 1e-2 as sensitivity
EPS_SENS = [1e-3, 1e-2]
OWN = 128
MIN_TARGETS = 20

# (job folder, model tag) -> label key in metadata/model_labels.csv; kind "q" (qloss9) or "t5" (log-probs)
RUNS = {
    ("pm1_main", "chronos-2"): ("chronos-2", "q"),
    ("pm1_main", "chronos-2-synth"): ("chronos-2-synth", "q"),
    ("pm1_main", "timesfm-2.5-200m-pytorch"): ("timesfm-2.5", "q"),
    ("pm1_main", "Toto-2.0-2.5B"): ("toto-2.0-base", "q"),
    ("pm1_main", "timesfm-2.0-500m-pytorch"): ("timesfm-2.0", "q"),
    ("pm1_tirex", "TiRex"): ("tirex-1.0", "q"),
    ("pm1_tirex", "TiRex-1.1-gifteval"): ("tirex-1.1-gifteval", "q"),
    ("pm1_moirai", "moirai-1.0-R-base"): ("moirai-1.0", "q"),
    ("pm1_t5", "chronos-t5-large"): ("chronos-t5", "t5"),
    ("pm1_q3", "chronos-2"): ("chronos-2", "q"),
    ("pm1_q3", "group_a_step-16000"): ("chronos-2", "q"),
    ("pm1_q3", "group_b_step-16000"): ("chronos-2", "q"),
    ("pm1_e4", "chronos-t5-small"): ("chronos-t5", "t5"),
    ("pm1_e4", "group_a_step-16000"): ("chronos-t5", "t5"),
    ("pm1_e4", "group_b_step-16000"): ("chronos-t5", "t5"),
}
SHARE_COND = {"q": "pre_same_matched", "t5": "same"}
GROUP_A = ["covid_deaths", "dominick", "fred_md", "m3_monthly", "nn5_daily", "restaurant", "traffic"]
GROUP_B = ["bitbrains_fast_storage", "bitbrains_rnd", "hierarchical_sales", "loop_seattle", "m5", "sz_taxi",
           "tourism_monthly"]
FRESH_NEW = ["quitobench_hourly", "sg_carpark", "energinet_2026"]
PRIMARY_MODELS = ["chronos-t5-large", "chronos-2", "TiRex", "timesfm-2.5-200m-pytorch"]   # F2 (plan §6)
TIREX_A_ONLY = ["m4_hourly", "m4_daily", "m4_weekly", "m4_monthly", "electricity_hourly", "electricity_weekly",
                "kdd_cup_2018", "temperature_rain"]                                       # as TW1
# source clusters for bootstrap CIs (datasets of one publisher / sensor network)
SOURCE = {"m4_hourly": "m4", "m4_daily": "m4", "m4_weekly": "m4", "m4_monthly": "m4", "m4_quarterly": "m4",
          "m4_yearly": "m4", "electricity_hourly": "uci_el", "electricity_weekly": "uci_el",
          "electricity_15min": "uci_el", "taxi_30min": "nyc_tlc", "taxi_1h": "nyc_tlc", "uber_tlc_hourly": "nyc_tlc",
          "uber_tlc_daily": "nyc_tlc", "nyc_taxi_2026": "nyc_tlc", "wind_farms_hourly": "wind", "wind_farms_daily": "wind",
          "solar_1h": "solar", "solar_gift_hourly": "solar", "wiki_daily_100k": "wiki", "wiki_pageviews_2026": "wiki",
          "bitbrains_fast_storage": "bitbrains", "bitbrains_rnd": "bitbrains", "mexico_city_bikes": "ecobici",
          "ecobici_2026": "ecobici", "traffic": "caltrans", "pems08": "caltrans", "loop_seattle": "loop"}
METHODS = ["share", "recall_nm", "conrecall", "classical", "loss", "mink"]
SECONDARY = ["recall_syn", "share_fixnm", "recall_same", "conrecall_log", "conrecall_g05", "nll_recall_nm"]


# ---------------------------------------------------------------- step 1: target scores

SEASON = {300: 12, 600: 6, 900: 96, 1800: 48, 3600: 24, 86400: 7, 7 * 86400: 1}


def season(name):
    step = load(base_name(name))[1]
    sec = step.total_seconds()
    if sec in SEASON:
        m = SEASON[sec]
    elif 28 * 86400 <= sec <= 31 * 86400:
        m = 12
    elif 89 * 86400 <= sec <= 92 * 86400:
        m = 4
    else:
        m = 1
    return m if OWN - math.ceil(64 / m) * m >= 32 else 1


def seasonal_naive_loss(h, y, m):
    """Seasonal naive with empirical h-step residual quantiles; mean scaled quantile loss (levels 0.1-0.9)."""
    h = np.asarray(h, np.float64)
    fill = np.nanmean(h) if np.isfinite(h).any() else 0.0
    q = np.zeros((len(LEVELS9), len(y)))
    for j in range(1, len(y) + 1):
        k = math.ceil(j / m)
        lag = k * m
        point = h[OWN - 1 + j - lag]
        point = fill if np.isnan(point) else point
        e = h[lag:] - h[:-lag] if lag < OWN else np.array([])
        e = e[np.isfinite(e)]
        q[:, j - 1] = point + (np.quantile(e, LEVELS9) if len(e) else 0.0)
    return float(scaled_qloss(q, y, LEVELS9, own_scale(h)).mean())


_series_cache = {}


def windows(job, tag, seed, name):
    """(history, future) of every target, rebuilt from targets/*.parquet (surrogates: stored values)."""
    t = pq.read_table(OUT / job / tag / f"seed{seed}" / "targets" / f"{name}.parquet").to_pandas()
    if is_surrogate(name):
        return [np.asarray(v, np.float32) for v in t.history], [np.asarray(v, np.float32) for v in t.future]
    base = base_name(name)
    if base not in _series_cache:
        _series_cache.clear()                     # one dataset per worker at a time (memory: wiki/m5/favorita are big)
        _series_cache[base] = load(base)[0]
    H = ALL_DATASETS[base]["H"]
    hist, fut = [], []
    for j, s, k in zip(t.pool_index, t.start, t.future_len):
        y = cut(np.asarray(_series_cache[base][j], np.float32), H)
        hist.append(y[s - OWN: s]); fut.append(y[s: s + k])
    return hist, fut


def target_scores(args):
    job, tag, seed, name = args
    key, kind = RUNS[(job, tag)]
    folder = "qloss" if kind == "q" else "logprobs"
    df = pq.read_table(OUT / job / tag / f"seed{seed}" / folder / f"{name}.parquet").to_pandas()
    if kind == "q":
        steps = df.qloss9.map(lambda v: np.asarray(v, np.float64))
    else:
        steps = df.logprobs.map(lambda v: -np.asarray(v, np.float64))    # NLL per future token
    df["L"] = steps.map(np.mean)
    df["worst"] = steps.map(lambda v: np.sort(v)[::-1][: max(1, int(np.ceil(0.2 * len(v))))].mean())
    has_nll = "loglik" in df.columns
    if has_nll:
        df["NLL"] = df.loglik.map(lambda v: -np.mean(v))
    none = df[df.condition == "none"].set_index("target")
    hist, fut = windows(job, tag, seed, name)
    m = season(name) if kind == "q" else None
    rows = []
    for i, r0 in none.iterrows():
        h = hist[i]
        own_std = np.nanstd(h) if np.isfinite(h).any() else 0.0
        if own_std <= 1e-5:
            continue                                                      # flat history: dropped (plan §7)
        g = df[df.target == i]
        L0 = r0.L

        def runs_of(cond, col="L"):
            return g[g.condition == cond].sort_values("run")[col].to_numpy()

        same, nm, mem, syn = runs_of(SHARE_COND[kind]), runs_of("fix_nm"), runs_of("fix_mem"), runs_of("fix_syn")
        lr = lambda x, e=EPS: np.log(x + e) - np.log(L0 + e)
        rec = dict(job=job, tag=tag, key=key, seed=seed, dataset=name, target=i, L0=L0,
                   share=float(np.mean(same) > L0),
                   recall_nm=float(np.mean(lr(nm))), conrecall=float(np.mean((nm - mem) / (L0 + EPS))),
                   loss=-L0, mink=-r0.worst,
                   recall_syn=float(np.mean(lr(syn))), share_fixnm=float(np.mean(nm) > L0),
                   recall_same=float(np.mean(lr(same))),
                   conrecall_log=float(np.mean(np.log(nm + EPS) - np.log(mem + EPS))),
                   conrecall_g05=float(np.mean((nm - 0.5 * mem) / (L0 + EPS))))
        for e in EPS_SENS:
            rec[f"recall_nm_eps{e:g}"] = float(np.mean(lr(nm, e)))
        for k in range(len(nm)):
            rec[f"recall_nm_k{k}"] = float(lr(nm[k]))
        if kind == "q":
            LSN = seasonal_naive_loss(h, fut[i], m)
            rec.update(LSN=LSN, classical=-(np.log(L0 + EPS) - np.log(LSN + EPS)), width80=r0.width80, season=m)
        else:
            rec.update(LSN=np.nan, classical=np.nan, width80=np.nan, season=np.nan)
        if has_nll:
            rec["nll_recall_nm"] = float(np.mean(runs_of("fix_nm", "NLL") - r0.NLL))
        rows.append(rec)
    return rows


def step_scores():
    jobs = []
    for (job, tag) in RUNS:
        for seed_dir in sorted((OUT / job / tag).glob("seed*")):
            sub = "qloss" if RUNS[(job, tag)][1] == "q" else "logprobs"
            for p in sorted((seed_dir / sub).glob("*.parquet")):
                jobs.append((job, tag, int(seed_dir.name[4:]), p.stem))
    jobs.sort(key=lambda a: (base_name(a[3]), a[0], a[1], a[2], a[3]))   # same dataset together (cache)
    print(f"{len(jobs)} files", flush=True)
    rows = []
    with ProcessPoolExecutor(12) as ex:
        for part in ex.map(target_scores, jobs, chunksize=8):
            rows.extend(part)
    T = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    T.to_parquet(RES / "target_scores.parquet")
    # dataset scores: share = mean of indicators, log-ratio / contrast / classical = median, loss / mink = mean
    agg = {c: "median" for c in T.columns if c.startswith(("recall", "conrecall", "classical", "nll_recall"))}
    agg.update(share="mean", share_fixnm="mean", loss="mean", mink="mean", L0="mean", width80="mean",
               target="count")
    D = T.groupby(["job", "tag", "key", "seed", "dataset"]).agg(agg).rename(columns={"target": "n_targets"})
    D = D.reset_index()
    D = D[D.n_targets >= MIN_TARGETS]
    D = D.groupby(["job", "tag", "key", "dataset"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    D.to_csv(RES / "dataset_scores.csv", index=False)
    print(f"{len(T)} targets, {len(D)} dataset scores -> {RES}", flush=True)


# ---------------------------------------------------------------- step 2: tests

def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def labels():
    L = pd.read_csv(ROOT / "metadata" / "model_labels.csv")
    return {(r.model, r.dataset): (r.label, r.confidence) for r in L.itertuples()}


def split_stats(x):
    """All sums sum_d s_d x_d over the 3432 ways to call 7 of the 14 datasets 'group A' (s = +1) vs 'B' (-1)."""
    n = len(x)
    out = []
    for S in itertools.combinations(range(n), n // 2):
        s = -np.ones(n)
        s[list(S)] = 1
        out.append(float((s * x).sum()))
    return np.array(out)


def f1(D, rep):
    """Detection on randomized exposure: D(d) = score(ckpt trained on d's group) - score(other ckpt)."""
    rep.append("== F1: detection on randomized exposure (E4 + Q3), exact stratified permutation, one-sided")
    res = []
    for method in METHODS:
        obs_sum, dists, n_tot, parts = 0.0, [], 0, []
        for job in ["pm1_e4", "pm1_q3"]:
            a = D[(D.job == job) & (D.tag == "group_a_step-16000")].set_index("dataset")[method]
            b = D[(D.job == job) & (D.tag == "group_b_step-16000")].set_index("dataset")[method]
            ds = [d for d in GROUP_A + GROUP_B if d in a.index and d in b.index]
            x = (a[ds] - b[ds]).to_numpy(float)
            if not np.isfinite(x).all() or len(ds) != 14:
                parts.append(f"{job}: n/a")
                continue
            s_obs = np.where(np.isin(ds, GROUP_A), 1.0, -1.0)
            obs_sum += float((s_obs * x).sum())
            dists.append(split_stats(x))
            n_tot += len(ds)
            parts.append(f"{job}: mean D {float((s_obs * x).mean()):+.4f}")
        if not dists:
            res.append((method, np.nan, np.nan)); rep.append(f"  {method:10s} n/a"); continue
        null = dists[0] if len(dists) == 1 else np.add.outer(dists[0], dists[1]).ravel()
        p = float((null >= obs_sum - 1e-12).mean())
        res.append((method, obs_sum / n_tot, p))
        rep.append(f"  {method:10s} pooled mean D {obs_sum / n_tot:+.4f}  p {p:.4f}   ({'; '.join(parts)})")
    adj = holm([r[2] if np.isfinite(r[2]) else 1.0 for r in res])
    rep.append("  Holm: " + ", ".join(f"{m} {a:.4f}" for (m, _, _), a in zip(res, adj)))
    return pd.DataFrame(res, columns=["method", "mean_D", "p"]).assign(p_holm=adj)


def f2(D, lab, rep, n_perm=20000):
    """Surrogates: Delta = score(d) - score(d@iaaft); AUC of Delta, documented seen vs unseen, mean over models."""
    rep.append("== F2: surrogate difference, AUC(seen vs unseen) of score(d) - score(d@iaaft); pooled = mean over "
               "the primary models, permutation of labels within model")
    rng = np.random.default_rng(0)
    res = []
    for method in ["share", "recall_nm", "conrecall", "loss"]:
        per, perm_null = [], []
        for tag in PRIMARY_MODELS:
            g = D[(D.tag == tag) & D.job.isin(["pm1_main", "pm1_tirex", "pm1_t5"])].set_index("dataset")[method]
            key = D[D.tag == tag].key.iloc[0] if (D.tag == tag).any() else None
            ds = [d for d in g.index if not is_surrogate(d) and d + "@iaaft" in g.index]
            delta = pd.Series({d: g[d] - g[d + "@iaaft"] for d in ds})
            lb = pd.Series({d: lab.get((key, d), ("?", "?")) for d in ds})
            keep = [d for d in ds if lb[d][1] == "documented" and lb[d][0] in ("seen", "unseen")]
            x, y = delta[keep].to_numpy(float), np.array([lb[d][0] == "seen" for d in keep])
            if y.sum() == 0 or (~y).sum() == 0:
                continue
            per.append((tag, auc(x[y], x[~y]), int(y.sum()), int((~y).sum())))
            perm_null.append(np.array([auc(x[p], x[~p]) for p in (rng.permutation(y) for _ in range(n_perm))]))
        if not per:
            res.append((method, np.nan, np.nan)); continue
        obs = float(np.mean([a for _, a, _, _ in per]))
        null = np.mean(perm_null, axis=0)
        p = float(((null >= obs - 1e-12).sum() + 1) / (n_perm + 1))
        res.append((method, obs, p))
        rep.append(f"  {method:10s} mean AUC {obs:.3f}  p {p:.4f}   per model: "
                   + ", ".join(f"{t} {a:.2f} ({s}/{u})" for t, a, s, u in per))
    adj = holm([r[2] if np.isfinite(r[2]) else 1.0 for r in res])
    rep.append("  Holm: " + ", ".join(f"{m} {a:.4f}" for (m, _, _), a in zip(res, adj)))
    return pd.DataFrame(res, columns=["method", "auc", "p"]).assign(p_holm=adj)


def descriptive(D, lab, rep):
    big = D[D.job.isin(["pm1_main", "pm1_tirex", "pm1_t5", "pm1_moirai"])]
    cols = METHODS + SECONDARY
    rep.append("\n== Descriptive: AUC documented seen vs unseen, real datasets (originals) / surrogates")
    rows = []
    for tag, g in big.groupby("tag"):
        key = g.key.iloc[0]
        for sur in [False, True]:
            sub = g[g.dataset.map(is_surrogate) == sur]
            lb = sub.dataset.map(lambda d: lab.get((key, base_name(d)), ("?", "?")))
            ok = lb.map(lambda v: v[1] == "documented" and v[0] in ("seen", "unseen"))
            s = sub[ok & lb.map(lambda v: v[0] == "seen")]
            u = sub[ok & lb.map(lambda v: v[0] == "unseen")]
            rows.append(dict(model=tag, surrogate=sur, n=f"{len(s)}/{len(u)}",
                             **{c: round(auc(s[c], u[c]), 2) for c in cols if c in sub}))
    T = pd.DataFrame(rows)
    rep.append(T.to_string(index=False))
    T.to_csv(RES / "auc_table.csv", index=False)

    rep.append("\n== Descriptive: false alarms on fresh new sources (score >= median of documented-seen originals)")
    rows = []
    for tag, g in big.groupby("tag"):
        key = g.key.iloc[0]
        orig = g[~g.dataset.map(is_surrogate)].set_index("dataset")
        seen = [d for d in orig.index if lab.get((key, d), ("?", "?")) == ("seen", "documented")]
        new = [d for d in FRESH_NEW if d in orig.index]
        if not seen:
            continue
        rows.append(dict(model=tag, **{c: f"{int((orig.loc[new, c] >= orig.loc[seen, c].median()).sum())}/{len(new)}"
                                       for c in METHODS if orig[c].notna().any()}))
    rep.append(pd.DataFrame(rows).to_string(index=False))

    rep.append("\n== Descriptive: twins")
    for a_tag, b_tag, how in [("TiRex", "TiRex-1.1-gifteval", "A-only vs other (TW1)"),
                              ("chronos-2", "chronos-2-synth", "Chronos-2 seen vs unseen")]:
        A = big[(big.tag == a_tag) & ~big.dataset.map(is_surrogate)].set_index("dataset")
        B = big[(big.tag == b_tag) & ~big.dataset.map(is_surrogate)].set_index("dataset")
        if A.empty or B.empty:
            continue
        ds = A.index.intersection(B.index)
        if a_tag == "TiRex":
            grp = pd.Series({d: d in TIREX_A_ONLY for d in ds})
            excl = {"solar_1h", "taxi_1h", "wind_farms_hourly", "wind_farms_daily"} | set(FRESH_NEW)
            grp = grp[[d for d in ds if d not in excl and not ALL_DATASETS[d].get("fresh")]]
        else:
            lb = {d: lab.get(("chronos-2", d), ("?", "?")) for d in ds}
            grp = pd.Series({d: lb[d][0] == "seen" for d in ds if lb[d][1] == "documented" and lb[d][0] in ("seen", "unseen")})
        line = []
        for c in METHODS:
            dlt = (A.loc[grp.index, c] - B.loc[grp.index, c])
            if dlt.notna().all():
                line.append(f"{c} {dlt[grp].mean() - dlt[~grp].mean():+.3f} (AUC {auc(dlt[grp], dlt[~grp]):.2f})")
        rep.append(f"  {a_tag} - {b_tag}, {how}: " + "; ".join(line))

    rep.append("\n== Descriptive: 2x2 (prefix redrawn vs fixed x share vs median log-ratio), AUC on originals")
    rows = []
    for tag, g in big.groupby("tag"):
        key = g.key.iloc[0]
        sub = g[~g.dataset.map(is_surrogate)]
        lb = sub.dataset.map(lambda d: lab.get((key, d), ("?", "?")))
        s, u = sub[lb == ("seen", "documented")], sub[lb == ("unseen", "documented")]
        rows.append(dict(model=tag, share_redrawn=round(auc(s.share, u.share), 2),
                         share_fixed=round(auc(s.share_fixnm, u.share_fixnm), 2),
                         logratio_redrawn=round(auc(s.recall_same, u.recall_same), 2),
                         logratio_fixed=round(auc(s.recall_nm, u.recall_nm), 2)))
    rep.append(pd.DataFrame(rows).to_string(index=False))

    rep.append("\n== Descriptive: predictability-adjusted share score (fit on non-members only: unseen + fresh)")
    for tag, g in big.groupby("tag"):
        key = g.key.iloc[0]
        sub = g[~g.dataset.map(is_surrogate)].copy()
        if sub.width80.isna().all():
            continue
        sub["lab"] = sub.dataset.map(lambda d: lab.get((key, d), ("?", "?")))
        nonmem = sub[sub.lab.map(lambda v: v[0] in ("unseen", "fresh-new-source") and v[1] == "documented")]
        X = lambda f: np.c_[np.ones(len(f)), np.log(f.L0 + EPS), np.log(f.width80 + EPS)]
        beta, *_ = np.linalg.lstsq(X(nonmem), nonmem.share, rcond=None)
        sub["resid"] = sub.share - X(sub) @ beta
        s, u = sub[sub.lab == ("seen", "documented")], sub[sub.lab == ("unseen", "documented")]
        rep.append(f"  {tag:28s} AUC raw {auc(s.share, u.share):.2f}  residual {auc(s.resid, u.resid):.2f}")


def step_tests():
    D = pd.read_csv(RES / "dataset_scores.csv")
    lab = labels()
    rep = [f"PM1 analysis (docs/prefix-mia-plan.md); {len(D)} dataset scores; eps {EPS}"]
    F1 = f1(D, rep)
    F2 = f2(D, lab, rep)
    F1.to_csv(RES / "f1.csv", index=False)
    F2.to_csv(RES / "f2.csv", index=False)
    descriptive(D, lab, rep)
    (RES / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    {"scores": step_scores, "tests": step_tests}[sys.argv[1]]()
