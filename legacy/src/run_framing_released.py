"""Block C: Released-model framing-shift audit (Chronos-T5, Chronos-3-large, Bolt-base, Synth control, TimesFM-2.0).

Tests whether ANY framing-locked memorization survives in released pretrained TSFMs on:
  1. Matched 2026 twin pairs (member source before cutoff vs. same source in 2026 — zero kind confound!).
  2. Stratified by series length: short fixed-origin series (len <= 600, little crop freedom) vs. long series (len > 2000).
  3. Includes pre-release / synthetic negative controls (Chronos-2-Synth, Bolt-base) AND horizon-neutral
     patch-periodicity contrasts (shift_8 - shift_16 for patch-16 models; shift_16 - shift_32 for patch-32 TimesFM-2.0).

    CONFIG=jobs/released_framing.json uv run python src/run_framing_released.py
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
import run_framing_tsfm as R
import measure_nohist as M
from codec_ts import future_logprobs, own_scale
from nh2_analysis import auc
from run_record import RunRecord
from ts_data import download, load

TWIN_PAIRS = [
    ("taxi_30min", "taxi_30min_2026"),
    ("taxi_1h", "nyc_taxi_2026"),
    ("pedestrian_counts", "pedestrian_counts_2026"),
    ("wind_farms_hourly", "wind_farms_hourly_2026"),
    ("mexico_city_bikes", "ecobici_2026"),
    ("uber_tlc_hourly", "uber_tlc_hourly_2026"),
]

# Short-series Chronos-T5 members vs non-members (len <= 576 -> fixed origin in pretraining!)
SHORT_MEMBERS = ["m4_hourly", "m4_daily", "m4_weekly", "m4_monthly", "temperature_rain"]
SHORT_NONMEMBERS = ["tourism_monthly", "restaurant", "covid_deaths", "dominick", "temperature_rain_2026"]


def sample_pair_windows(datasets, L=512, H=64, max_series=250, seed=0):
    rows = []
    for ds, side, pair in datasets:
        S, _ = load(ds)
        rng = np.random.default_rng([seed, hash(ds) & 0xffffffff])
        picked = 0
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float32)
            if len(y) < L + H + 32:
                continue
            # Take window from inside the trained portion (not the held-out last 20% for members)
            hi = int(len(y) * 0.8) - H if side == "M" else len(y) - H
            if hi <= L + 32:
                continue
            s = int(rng.integers(L + 32, hi + 1))
            p, f = y[s - L: s], y[s: s + H]
            if not np.isfinite(f).all() or np.nanstd(f) < 1e-6 or np.isnan(p).mean() > 0.15 or np.nanstd(p) < 1e-6:
                continue
            rows.append(dict(pair=pair, dataset=ds, side=side, series=int(j), orig_len=int(len(y)),
                             past=p.copy(), future=f.copy()))
            picked += 1
            if picked >= max_series:
                break
    return pd.DataFrame(rows)


def sample_short_windows(members, nonmembers, max_series=250, seed=0):
    """Short series (128 <= len <= 576): take the ENTIRE series up to H=64 (zero left-crop freedom!)."""
    rows = []
    for ds, side in [(d, "M") for d in members] + [(d, "N") for d in nonmembers]:
        S, _ = load(ds)
        rng = np.random.default_rng([seed + 99, hash(ds) & 0xffffffff])
        picked = 0
        for j in rng.permutation(len(S)):
            y = np.asarray(S[j], dtype=np.float32)
            if len(y) < 130 or len(y) > 576:
                continue
            p, f = y[:-64], y[-64:]
            if not np.isfinite(f).all() or np.nanstd(f) < 1e-6 or np.isnan(p).mean() > 0.15 or np.nanstd(p) < 1e-6:
                continue
            # left-pad past to 512 with NaN so it enters cleanly
            p512 = np.concatenate([np.full(512 - len(p), np.nan, dtype=np.float32), p])
            rows.append(dict(pair="short_fixed_origin", dataset=ds, side=side, series=int(j),
                             orig_len=int(len(y)), past=p512, future=f.copy()))
            picked += 1
            if picked >= max_series:
                break
    return pd.DataFrame(rows)


def eval_t5_released(model_name, W, device, bs=256):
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
            # drop k oldest *observed* values
            obs_idx = np.flatnonzero(np.isfinite(p))
            pk = p[obs_idx[k]:] if len(obs_idx) > k + 16 else p
            ids, mask, lab, *_ = M.encode(tok, None, pk, f, own_scale(pk), 512)
            pairs.append(dict(ids=ids, mask=mask, labels=lab))
        res[f"trim{k}"] = run_p(pairs)
    del bk, model; torch.cuda.empty_cache()
    return pd.DataFrame({
        "scale_drop_2%": res["m1.0"] - 0.5 * (res["m0.98"] + res["m1.02"]),
        "trim_drop_4": res["m1.0"] - res["trim4"],
        "trim_drop_16": res["m1.0"] - res["trim16"],
        "raw_oracle": res["m1.0"],
    })


def eval_q_released(kind, model_name, W, device, bs=128):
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

    shifts = [1, 8, 16, 32] if kind == "timesfm" else [1, 8, 16]
    q0 = R._forecast_q(bk, past_all, 64, bs)
    step0 = C3.pinball(yn_all, C3.norm(q0, loc_all, scale_all)[:, i9], lv9)
    l0 = step0.mean(1)
    out = {"raw_loss": -l0}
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
        out["sawtooth_16_vs_32"] = out["shift_16"] - out["shift_32"]
    else:
        out["sawtooth_8_vs_16"] = out["shift_8"] - out["shift_16"]
    del bk; torch.cuda.empty_cache()
    return pd.DataFrame(out)


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    with RunRecord(out, config) as record:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        pair_ds = [(m, "M", m) for m, _ in TWIN_PAIRS] + [(n, "N", m) for m, n in TWIN_PAIRS]
        for ds in {d for d, _, _ in pair_ds} | set(SHORT_MEMBERS) | set(SHORT_NONMEMBERS):
            record.add_data(ds, download(ds))

        W_twins = sample_pair_windows(pair_ds, max_series=config.get("max_series", 250))
        W_short = sample_short_windows(SHORT_MEMBERS, SHORT_NONMEMBERS, max_series=config.get("max_series", 250))
        print(f"Sampled {len(W_twins)} twin windows ({len(TWIN_PAIRS)} pairs) + {len(W_short)} short fixed-origin windows", flush=True)

        rows, rep = [], ["Block C: Released-Model Framing-Shift Audit (0.50 = chance)", ""]
        for spec in config["models"]:
            tag, kind, name = spec["tag"], spec["kind"], spec["name"]
            for split_name, W in [("twins_long", W_twins), ("short_fixed", W_short)]:
                t0 = time.time()
                sc = eval_t5_released(name, W, device) if kind == "t5" else eval_q_released(kind, name, W, device)
                df = W[["pair", "dataset", "side", "series", "orig_len"]].reset_index(drop=True).join(sc)
                pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out / f"{tag}_{split_name}.parquet")
                rep.append(f"== {tag} ({split_name}, {len(W)} series, {time.time() - t0:.1f}s)")
                for col in sc.columns:
                    if split_name == "twins_long":
                        per = [auc(g[g.side == "M"][col], g[g.side == "N"][col])
                               for _, g in df.groupby("pair")
                               if (g.side == "M").sum() >= 5 and (g.side == "N").sum() >= 5]
                        a = float(np.nanmean(per)) if per else float("nan")
                    else:
                        a = auc(df[df.side == "M"][col], df[df.side == "N"][col])
                    m_all = df[df.side == "M"][col].dropna().to_numpy()
                    n_all = df[df.side == "N"][col].dropna().to_numpy()
                    thr = np.quantile(n_all, 0.99)
                    tpr1 = float((m_all > thr).mean())
                    rows.append(dict(model=tag, split=split_name, score=col, auc=a, tpr1=tpr1))
                    rep.append(f"  {col:20s}  AUC={a:.3f}  TPR@1%={tpr1:.3f}")
                rep.append("")
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
        (out / "report.txt").write_text("\n".join(rep) + "\n")
        print("\n".join(rep), flush=True)
    print("done")


if __name__ == "__main__":
    main()
