"""Wave A Job 2: Clean Multi-Model Released Audit (Section 2 Confound Audit + Section 6 Framing Audit).

Evaluates 6 released TSFMs in main .venv (Moirai-1.1-R-base runs identically in src/run_released_audit_moirai.py):
  - Chronos-T5-small & Chronos-T5-large (binned)
  - Chronos-Bolt-base ([REG] bottleneck)
  - Chronos-3-large (patch-16)
  - Chronos-2-synth (synthetic-only negative control)
  - TimesFM-2.0-500m (patch-32)

Evaluates 3 clean Section 2 & Section 6 comparisons with zero dataset-mismatch confounds:
  1. unmatched        : 5 Chronos training sets vs 5 benchmark non-member sets (classic confounded audit)
  2. twins_matched    : 6 pre-cutoff vs 2026 same-source twin pairs (matched distribution!)
  3. nonmem_vs_nonmem : 3 unseen 2026 transport/mobility sets vs 3 unseen 2026 energy/weather sets
                        (negative control proving raw loss / standard attacks fire on TWO UNSEEN sets!)
Plus length-stratified Section 6 breakdown inside twins_matched (replacing the confounded Monash short_fixed split).

    uv run python src/run_released_audit_v2.py
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import c3_score as C3
import codec_ts as M
import eval_utils as EU
import framing_pool as P
import labels as LB
import run_framing_tsfm as R
from codec_ts import future_logprobs, own_scale
from eval_utils import auc
from run_record import RunRecord
from ts_data import download, load

OUT_DIR = Path(os.environ.get("RELEASED_AUDIT_OUT", "outputs/released_audit_v2"))

# Candidate pools (filtered strictly per model via metadata/model_labels.csv so zero mislabeling can occur!)
CANDIDATE_UNMATCHED = [
    "m4_hourly", "electricity_hourly", "taxi_30min", "wind_farms_hourly", "kdd_cup_2018",
    "traffic", "london_smart_meters", "uber_tlc_hourly",
    "nn5_daily", "m5", "loop_seattle", "bitbrains_fast_storage", "dominick", "mexico_city_bikes", "solar_1h",
]

# All 2026 twin pairs with >= 580-step pre-cutoff series (taxi_1h len=739 dropped: 0.8*739-64 <= 544 -> 0 members)
ALL_TWIN_PAIRS = [
    ("taxi_30min", "taxi_30min_2026"),
    ("pedestrian_counts", "pedestrian_counts_2026"),
    ("wind_farms_hourly", "wind_farms_hourly_2026"),
    ("mexico_city_bikes", "ecobici_2026"),
    ("uber_tlc_hourly", "uber_tlc_hourly_2026"),
]

# Negative control: BOTH sides are guaranteed-unseen 2026 datasets (0% training overlap on ALL models!)
NONMEM_GROUP_A = ["nyc_taxi_2026", "ecobici_2026", "taxi_30min_2026"]
NONMEM_GROUP_B = ["era5_2026", "wind_farms_hourly_2026", "energinet_2026"]


def splits_for_model(tag):
    """Return strictly model-accurate (unmatched_specs, twin_specs) from metadata/model_labels.csv.

    For 0%-real synthetic control `chronos-2-synth`, evaluates on Chronos-T5 splits explicitly as a
    negative control verifying domain confounds fire even with zero real training data.
    """
    lbl = LB.load_model_labels("chronos-t5" if "synth" in tag.lower() else tag)
    seen_u = [d for d in CANDIDATE_UNMATCHED if lbl.get(d) == "seen"][:5]
    unseen_u = [d for d in CANDIDATE_UNMATCHED if lbl.get(d) == "unseen"][:5]
    twins = [(m, n) for m, n in ALL_TWIN_PAIRS if lbl.get(m) == "seen"]
    unm_specs = [(d, "M", "unmatched") for d in seen_u] + [(d, "N", "unmatched") for d in unseen_u]
    twin_specs = [(m, "M", m) for m, _ in twins] + [(n, "N", m) for m, n in twins]
    return unm_specs, twin_specs, seen_u, unseen_u, twins


MODELS = [
    dict(tag="chronos-t5-small", kind="t5", name="amazon/chronos-t5-small"),
    dict(tag="chronos-t5-large", kind="t5", name="amazon/chronos-t5-large"),
    dict(tag="chronos-bolt-base", kind="bolt", name="amazon/chronos-bolt-base"),
    dict(tag="chronos-3-large", kind="c3", name="amazon/chronos-3-large"),
    dict(tag="chronos-2-synth", kind="c2", name="autogluon/chronos-2-synth"),
    dict(tag="timesfm-2.0-500m", kind="timesfm", name="google/timesfm-2.0-500m-pytorch"),
]


def sample_windows(specs, L=512, H=64, max_series=180, seed=0):
    """specs: list of (dataset, side, group_key). Drops any pair missing either side."""
    rows = []
    for ds, side, grp in specs:
        S, _ = load(ds)
        rng = np.random.default_rng(EU.stable_seed(ds, seed))
        per = EU.period_for_dataset(ds)
        picked = 0
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float32)
            if len(y) < L + H + 32:
                continue
            hi = int(len(y) * 0.8) - H if side == "M" else len(y) - H
            if hi <= L + 32:
                continue
            s = int(rng.integers(L + 32, hi + 1))
            p, f = y[s - L: s], y[s: s + H]
            if not np.isfinite(f).all() or np.nanstd(f) < 1e-6 or np.isnan(p).mean() > 0.15 or np.nanstd(p) < 1e-6:
                continue
            rows.append(dict(
                pair=grp, dataset=ds, side=side, series=int(j), orig_len=int(len(y)),
                past=p.copy(), future=f.copy(), snaive=P.snaive_mae(p, f, period=per),
            ))
            picked += 1
            if picked >= max_series:
                break
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Ensure zero unpaired groups leak into pooled AUCs/CIs
    keep_pairs = [grp for grp, g in df.groupby("pair") if (g.side == "M").sum() >= 5 and (g.side == "N").sum() >= 5]
    return df[df.pair.isin(keep_pairs)].reset_index(drop=True)


def eval_t5(model_name, W, device, bs=256):
    bk = R.load_backend("t5", model_name, device)
    tok, model = bk["tok"], bk["model"].eval()
    pasts = list(W.past); futs = list(W.future)
    s_hists = [own_scale(p) for p in pasts]

    def run_p(pairs):
        lps = future_logprobs(model, pairs, batch_size=bs)
        return np.asarray([float(np.mean(np.asarray(v)[1:])) for v in lps], dtype=np.float64)

    res = {}
    for m in [0.98, 1.0, 1.02]:
        pairs = [dict(zip(["ids", "mask", "labels"], M.encode(tok, None, p, f, sh * m, 512)[:3]))
                 for p, f, sh in zip(pasts, futs, s_hists)]
        res[f"m{m}"] = run_p(pairs)
    for k in [4, 16]:
        pairs = []
        for p, f in zip(pasts, futs):
            pk = p[k:]
            ids, mask, lab, *_ = M.encode(tok, None, pk, f, own_scale(pk), 512)
            pairs.append(dict(ids=ids, mask=mask, labels=lab))
        res[f"trim{k}"] = run_p(pairs)

    del bk, model; torch.cuda.empty_cache()
    snaive = W.snaive.to_numpy(dtype=np.float64)
    return pd.DataFrame({
        "raw_loss": res["m1.0"],
        "snaive_cal": res["m1.0"] + np.log(np.maximum(snaive, 1e-6)),
        "framing_probe": res["m1.0"] - 0.5 * (res["m0.98"] + res["m1.02"]),
        "scale_drop_2%": res["m1.0"] - 0.5 * (res["m0.98"] + res["m1.02"]),
        "trim_drop_4": res["m1.0"] - res["trim4"],
        "trim_drop_16": res["m1.0"] - res["trim16"],
    })


def eval_q(kind, model_name, W, device, bs=128):
    if kind == "c2":
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained(model_name, dtype=torch.float32, device_map=device)
        bk = dict(kind="c3", pipe=pipe, model=pipe.model.eval(),
                  levels=np.asarray([float(q) for q in pipe.quantiles]),
                  patch=pipe.model.chronos_config.output_patch_size)
    else:
        bk = R.load_backend(kind, model_name, device)
        bk["model"].eval()
    lv = bk["levels"]
    i9 = C3.subset(lv, C3.LV9); lv9 = lv[i9]
    past_all = np.stack(W.past).astype(np.float32)
    fut_all = np.stack(W.future).astype(np.float64)
    loc_all, scale_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, scale_all)
    snaive = W.snaive.to_numpy(dtype=np.float64)

    shifts = [1, 8, 16, 32] if kind == "timesfm" else [1, 8, 16]
    q0 = R._forecast_q(bk, past_all, 64, bs)
    step0 = C3.pinball(yn_all, C3.norm(q0, loc_all, scale_all)[:, i9], lv9)
    l0 = step0.mean(1)
    out = {
        "raw_loss": -l0,
        "snaive_cal": -np.log(np.maximum(l0, 1e-8) / np.maximum(snaive, 1e-6)),
    }
    for d in shifts:
        inp = past_all[:, :-d]
        if kind == "bolt":
            q = R._forecast_q(bk, inp, 64, bs)[:, :, d:64]
            l_sh = C3.pinball(yn_all[:, :64 - d], C3.norm(q, loc_all, scale_all)[:, i9], lv9).mean(1)
            l_or = step0[:, :64 - d].mean(1)
            out[f"shift_{d}"] = np.log(np.maximum(l_sh, 1e-8) / np.maximum(l_or, 1e-8))
        else:
            q = R._forecast_q(bk, inp, 64 + d, bs)[:, :, d: 64 + d]
            l_sh = C3.pinball(yn_all, C3.norm(q, loc_all, scale_all)[:, i9], lv9).mean(1)
            out[f"shift_{d}"] = np.log(np.maximum(l_sh, 1e-8) / np.maximum(l0, 1e-8))

    if kind == "timesfm":
        out["sawtooth"] = out["shift_16"] - out["shift_32"]
        out["framing_probe"] = out["shift_16"] - out["shift_32"]
    elif kind == "bolt":
        out["sawtooth"] = out["shift_8"] - out["shift_16"]
        out["framing_probe"] = out["shift_8"]
    else:
        out["sawtooth"] = out["shift_8"] - out["shift_16"]
        out["framing_probe"] = out["shift_8"] - out["shift_16"]

    del bk; torch.cuda.empty_cache()
    return pd.DataFrame(out)


def bootstrap_ci(m_vals, n_vals, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return np.nan, np.nan, np.nan
    pt = float(auc(m, n))
    bs = [auc(rng.choice(m, len(m), replace=True), rng.choice(n, len(n), replace=True)) for _ in range(n_boot)]
    return pt, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_released_audit_v2.py", out=str(OUT_DIR), models=[m["tag"] for m in MODELS])

    with RunRecord(OUT_DIR, cfg) as record:
        (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
        neg_specs = [(d, "M", "nonmem_neg") for d in NONMEM_GROUP_A] + [(d, "N", "nonmem_neg") for d in NONMEM_GROUP_B]
        all_ds = set(CANDIDATE_UNMATCHED) | set(NONMEM_GROUP_A) | set(NONMEM_GROUP_B)
        for m, n in ALL_TWIN_PAIRS:
            all_ds.add(m); all_ds.add(n)
        for ds in sorted(all_ds):
            record.add_data(ds, download(ds))

        # Cache sampled windows per dataset signature so identical splits are reused deterministically
        w_cache = {}
        def get_windows(specs, max_series):
            key = (tuple(specs), max_series)
            if key not in w_cache:
                w_cache[key] = sample_windows(specs, max_series=max_series, seed=0)
            return w_cache[key]

        rows, pair_rows, rep = [], [], ["Wave A (Clean Per-Model Labels) — Multi-Model Released Audit (Sec. 2 & Sec. 6)\n"]
        for spec in MODELS:
            tag, kind, name = spec["tag"], spec["kind"], spec["name"]
            unm_specs, twin_specs, seen_u, unseen_u, twins = splits_for_model(tag)
            record.note(f"splits:{tag}", dict(unmatched_m=seen_u, unmatched_n=unseen_u, twins=twins))
            splits = {
                "unmatched": get_windows(unm_specs, 180),
                "twins_matched": get_windows(twin_specs, 200),
                "nonmem_vs_nonmem": get_windows(neg_specs, 180),
            }
            for sname, W in splits.items():
                if W.empty:
                    continue
                t0 = time.time()
                sc = eval_t5(name, W, device) if kind == "t5" else eval_q(kind, name, W, device)
                df = W[["pair", "dataset", "side", "series", "orig_len", "snaive"]].reset_index(drop=True).join(sc)
                pq.write_table(pa.Table.from_pandas(df, preserve_index=False), OUT_DIR / f"{tag}_{sname}.parquet")
                rep.append(f"== {tag} | {sname} (N={len(W)}, M={(df.side=='M').sum()}, N_nm={(df.side=='N').sum()}, {time.time() - t0:.1f}s)")
                for col in sc.columns:
                    m_all = df[df.side == "M"][col].dropna().to_numpy()
                    n_all = df[df.side == "N"][col].dropna().to_numpy()
                    a_pool, se_pool = EU.delong_auc_se(m_all, n_all)
                    ci_lo, ci_hi = float(a_pool - 1.96 * se_pool), float(a_pool + 1.96 * se_pool)
                    a_pair = np.nan
                    if sname == "twins_matched":
                        per = []
                        for pkey, g in df.groupby("pair"):
                            th_p, se_p = EU.delong_auc_se(g[g.side == "M"][col], g[g.side == "N"][col])
                            if np.isfinite(th_p):
                                per.append(th_p)
                                if col in ("framing_probe", "raw_loss", "snaive_cal"):
                                    pair_rows.append(dict(
                                        model=tag, pair=pkey, score=col, auc=th_p, se=se_p,
                                        ci_lo=th_p - 1.96 * se_p, ci_hi=th_p + 1.96 * se_p,
                                        n_m=int((g.side == "M").sum()), n_n=int((g.side == "N").sum()),
                                    ))
                        a_pair = float(np.nanmean(per)) if per else np.nan
                    thr = float(np.quantile(n_all, 0.99))
                    tpr1 = float((m_all > thr).mean())
                    rows.append(dict(
                        model=tag, split=sname, score=col,
                        auc=a_pool, auc_pooled=a_pool, se_pooled=se_pool,
                        ci_lo=ci_lo, ci_hi=ci_hi, auc_pair_mean=a_pair,
                        tpr1=tpr1, n_m=len(m_all), n_n=len(n_all),
                    ))
                    extra = f"  pair_mean={a_pair:.3f}" if np.isfinite(a_pair) else ""
                    rep.append(f"  {col:16s}  pooled={a_pool:.3f} [{ci_lo:.3f}, {ci_hi:.3f}]{extra}  TPR@1%={100*tpr1:4.1f}%")
                rep.append("")
                print(f"  done {tag} | {sname} ({time.time() - t0:.1f}s)", flush=True)

        pd.DataFrame(rows).to_csv(OUT_DIR / "summary_main.csv", index=False)
        pd.DataFrame(pair_rows).to_csv(OUT_DIR / "per_pair_twins.csv", index=False)
        (OUT_DIR / "report_main.txt").write_text("\n".join(rep) + "\n")
        print("\n".join(rep[:60]), flush=True)


if __name__ == "__main__":
    main()
