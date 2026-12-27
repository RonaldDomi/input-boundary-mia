"""TW6 step 2: tests of docs/inference-validation-plan.md (T1 extended, T3 Toto before/after, T5 fresh 2x2) and
per-model AUC on all datasets, from outputs/tw6_analysis/tw6_scores.csv (src/tw6_scores.py). Analysed 2026-11-04.

    uv run python src/tw6_tests.py > outputs/tw6_analysis/tests.txt
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "outputs" / "tw6_analysis"
S = pd.read_csv(HERE / "tw6_scores.csv")
L = pd.read_csv(ROOT / "metadata" / "model_labels.csv")
OLD = {"ts_q1_sweep", "ta4_ourbench", "tw1_tirex", "ts_q2_timesfm", "tw4_toto", "tw5_tirex2", "tw3_moirai_v2"}
FRESH = ["quitobench_hourly", "sg_carpark", "energinet_2026", "wiki_pageviews_2026", "era5_2026", "nyc_taxi_2026",
         "ecobici_2026"]
rng = np.random.default_rng(0)


def labkey(k):
    return k.rsplit("-", 1)[0] if k.startswith("moirai") else k


def lab(k):
    return L[L.model == labkey(k)].set_index("dataset")[["label", "confidence"]]


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def perm_p(a, b, stat, n=200000):
    """one-sided p for stat(a, b) >= observed; exact when small."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate([a, b]); na = len(a)
    obs = stat(a, b)
    combos = None
    from math import comb
    if comb(len(x), na) <= n:
        vals = [stat(x[list(c)], np.delete(x, list(c))) for c in itertools.combinations(range(len(x)), na)]
        vals = np.array(vals)
        return obs, float((vals >= obs - 1e-12).mean())
    cnt = 0
    for _ in range(n // 1000):
        idx = np.argsort(rng.random((1000, len(x))), axis=1)
        for row in idx:
            cnt += stat(x[row[:na]], x[row[na:]]) >= obs - 1e-12
    return obs, (cnt + 1) / (n + 1)


meandiff = lambda a, b: a.mean() - b.mean()

# ---------- per-model AUC, documented seen vs unseen, old 34 / all 49 ----------
print("== AUC documented seen vs unseen (codec / loss / minK); old34 and all")
rows = []
for k in S.key.unique():
    g = S[S.key == k].set_index("dataset").join(lab(k))
    g = g[g.confidence == "documented"]
    out = dict(model=k)
    for name, sub in [("old", g[g.folder.isin(OLD)]), ("all", g)]:
        s, u = sub[sub.label == "seen"], sub[sub.label == "unseen"]
        out[f"n_{name}"] = f"{len(s)}/{len(u)}"
        for m in ["codec", "loss", "mink"]:
            out[f"{m}_{name}"] = round(auc(s[m], u[m]), 2)
    rows.append(out)
T = pd.DataFrame(rows)
print(T.to_string(index=False))

# ---------- T5 fresh 2x2 ----------
print("\n== T5: fresh-seen-source vs fresh-new-source (codec score), FP = new-source above median documented seen")
rows = []
for k in S.key.unique():
    g = S[S.key == k].set_index("dataset").join(lab(k))
    fs = g[(g.label == "fresh-seen-source")]
    fn = g[(g.label == "fresh-new-source")]
    seen_med = g[(g.label == "seen") & (g.confidence == "documented")].codec.median()
    uns_med = g[(g.label == "unseen") & (g.confidence == "documented")].codec.median()
    rows.append(dict(model=k, n=f"{len(fs)}/{len(fn)}", conf=",".join(sorted(set(fs.confidence))),
                     auc=round(auc(fs.codec, fn.codec), 2), auc_loss=round(auc(fs.loss, fn.loss), 2),
                     fp_new=f"{int((fn.codec > seen_med).sum())}/{len(fn)}",
                     seen_src_above_seen_med=f"{int((fs.codec > seen_med).sum())}/{len(fs)}",
                     med_seen=round(seen_med, 3), med_unseen=round(uns_med, 3),
                     fresh_new=" ".join(f"{d[:6]}={v:.2f}" for d, v in fn.codec.items()),
                     fresh_seen=" ".join(f"{d[:6]}={v:.2f}" for d, v in fs.codec.items())))
F = pd.DataFrame(rows)
print(F.to_string(index=False))
# pooled within families (dataset-level mean over family members with fresh-seen labels)
print("\npooled (models with any fresh-seen-source): mean AUC", F[F.n.str[0] != "0"].auc.mean().round(3))

# ---------- T3 Toto ----------
print("\n== T3 Toto: D = FT - base; seen-after-FT (ft seen & base unseen, documented) vs fresh-new-source")
b = S[S.key == "toto-2.0-base"].set_index("dataset")
f = S[S.key == "toto-2.0-ft"].set_index("dataset")
lf, lb = lab("toto-2.0-ft"), lab("toto-2.0-base")
D = (f[["codec", "loss", "mink"]] - b[["codec", "loss", "mink"]]).join(lf.add_suffix("_ft")).join(lb.add_suffix("_b"))
treat = D[(D.label_ft == "seen") & (D.confidence_ft == "documented") & (D.label_b == "unseen")]
treat_any = D[(D.label_ft == "seen") & (D.label_b == "unseen")]
ctrl = D[D.label_ft == "fresh-new-source"]
fs = D[D.label_ft == "fresh-seen-source"]
print("treated n", len(treat), "(any conf", len(treat_any), ") control n", len(ctrl), list(ctrl.index))
for m in ["codec", "loss", "mink"]:
    for name, tr in [("documented", treat), ("any", treat_any)]:
        obs, p = perm_p(tr[m].values, ctrl[m].values, lambda a, c: auc(a, c))
        print(f"  {m:5s} {name:10s}: mean D treated {tr[m].mean():+.3f}, control {ctrl[m].mean():+.3f}, "
              f"fresh-seen {fs[m].mean():+.3f}; AUC {obs:.2f}, one-sided exact p {p:.4f}")
print("  D codec on control:", ctrl.codec.round(3).to_dict())
print("  D codec treated: share > 0:", round((treat.codec > 0).mean(), 2), "median", round(treat.codec.median(), 3))
print("  labels of other datasets:", D[~D.index.isin(treat_any.index) & ~D.index.isin(ctrl.index)][["label_ft", "label_b"]].value_counts().to_dict())

# ---------- T1 extended: Chronos-2 vs Synth ----------
print("\n== T1 extended: D = Chronos-2 - Synth on Chronos-2 seen vs unseen (documented), all datasets")
c2 = S[S.key == "chronos-2"].set_index("dataset")
sy = S[S.key == "chronos-2-synth"].set_index("dataset")
D1 = (c2[["codec", "loss", "mink"]] - sy[["codec", "loss", "mink"]]).join(lab("chronos-2")).join(c2.folder)
D1 = D1[D1.confidence == "documented"]
for name, sub in [("all", D1), ("old34", D1[D1.folder.isin(OLD)]), ("new", D1[~D1.folder.isin(OLD)])]:
    s, u = sub[sub.label == "seen"], sub[sub.label == "unseen"]
    for m in ["codec", "loss"]:
        obs, p = perm_p(s[m].values, u[m].values, lambda a, c: auc(a, c))
        print(f"  {name:6s} {m:5s}: n {len(s)}/{len(u)} mean D seen {s[m].mean():+.3f} unseen {u[m].mean():+.3f}; "
              f"AUC {obs:.2f} p {p:.4f}")
fsrc = D1[D1.label.str.startswith("fresh")]
print("  fresh rows:", fsrc[["label", "codec"]].round(3).to_dict("index"))

# ---------- TiRex twin on new datasets (descriptive) ----------
print("\n== TiRex 1.0 - 1.1 on new datasets (descriptive)")
t0 = S[(S.key == "tirex-1.0") & (S.folder == "tw6_newdata")].set_index("dataset")
t1 = S[(S.key == "tirex-1.1-gifteval") & (S.folder == "tw6_newdata")].set_index("dataset")
dd = (t0.codec - t1.codec).to_frame("D").join(lab("tirex-1.0").label.rename("l10")).join(lab("tirex-1.1-gifteval").label.rename("l11"))
print(dd.round(3).to_string())
T.to_csv(HERE / "tw6_auc.csv", index=False); F.to_csv(HERE / "tw6_fresh.csv", index=False)

# ---------- by frequency (hourly vs rest): medians of the share score per label ----------
from moirai_forecast import DATASET_FREQ, dataset_patch_size  # noqa: E402
for d in S.dataset.unique():
    dataset_patch_size(d)                                        # fills DATASET_FREQ from the time step
print("\n== Median share score per label, hourly datasets only (H) and all")
rows = []
for k in S.key.unique():
    g = S[S.key == k].set_index("dataset").join(lab(k))
    g = g[(g.confidence == "documented") | g.label.str.startswith("fresh")]
    h = g[[DATASET_FREQ[d] == "H" for d in g.index]]
    rows.append(dict(model=k, **{f"H_{l}": f"{h[h.label == l].codec.median():.2f} (n={int((h.label == l).sum())})"
                                for l in ["seen", "unseen", "fresh-new-source", "fresh-seen-source"]}))
print(pd.DataFrame(rows).to_string(index=False))

# ---------- twin differences on the fresh data ----------
print("\n== Twin differences (A - B, share score) on fresh datasets")
for a, b_ in [("chronos-2", "chronos-2-synth"), ("tirex-1.0", "tirex-1.1-gifteval"),
              ("tirex-2-gifteval-pretrain", "tirex-2-gifteval-zs"), ("toto-2.0-ft", "toto-2.0-base")]:
    A = S[S.key == a].set_index("dataset").codec
    B = S[S.key == b_].set_index("dataset").codec
    dd = (A - B).reindex(FRESH).round(3)
    print(f"  {a} - {b_}: " + "  ".join(f"{d}={v:+.3f}" for d, v in dd.items()))
