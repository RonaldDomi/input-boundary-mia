"""Wave E1 — Model-Size Scaling Laws of Framing-Locked Memorization (8M -> 710M params, 90x scale).

Tests how memorization, copy threshold (doses 1, 4, 16, 64), and framing lock scale across:
  - Chronos-T5 (binned): tiny (8M), mini (20M), small (46M), base (200M), large (710M)
  - Chronos-3 (patched p=16): tiny, mini, small, base, large
All models use automatic <5% held-out drift LR gating on seed 0 and run 2 seeds [0, 1].
Moirai-1.1 (small 14M, base 91M, large 311M) runs identically in src/run_scaling_laws_moirai.py.

    uv run python src/run_scaling_laws.py
"""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import framing_pool as P
import run_framing_tsfm as FTS
from run_record import RunRecord
from ts_data import download

OUT_DIR = Path(os.environ.get("SCALING_LAWS_OUT", "outputs/scaling_laws"))

MODELS = [
    # Chronos-T5 family (8.4M -> 709M) — ALL use effective_batch_size=64 via grad_accum for equal optimizer steps!
    dict(tag="chronos-t5-tiny",  kind="t5", model="amazon/chronos-t5-tiny",  params_m=8,   lr_grid=[3e-4, 1e-4, 5e-5], bs=64, sbs=256),
    dict(tag="chronos-t5-mini",  kind="t5", model="amazon/chronos-t5-mini",  params_m=20,  lr_grid=[2e-4, 1e-4, 5e-5], bs=64, sbs=256),
    dict(tag="chronos-t5-small", kind="t5", model="amazon/chronos-t5-small", params_m=46,  lr_grid=[1e-4, 5e-5],       bs=64, sbs=256),
    dict(tag="chronos-t5-base",  kind="t5", model="amazon/chronos-t5-base",  params_m=201, lr_grid=[5e-5, 2e-5, 1e-5], bs=32, sbs=128),
    dict(tag="chronos-t5-large", kind="t5", model="amazon/chronos-t5-large", params_m=709, lr_grid=[2e-5, 1e-5, 5e-6], bs=16, sbs=64),
    # Chronos-3 family (24.7M -> 1507M) — extended lower LR grid so large/base strictly pass <5% drift gate!
    dict(tag="chronos-3-tiny",   kind="c3", model="amazon/chronos-3-tiny",   params_m=25,   lr_grid=[5e-5, 2e-5, 1e-5, 5e-6], bs=64, sbs=256),
    dict(tag="chronos-3-mini",   kind="c3", model="amazon/chronos-3-mini",   params_m=46,   lr_grid=[2e-5, 1e-5, 5e-6, 2e-6], bs=64, sbs=256),
    dict(tag="chronos-3-small",  kind="c3", model="amazon/chronos-3-small",  params_m=156,  lr_grid=[1e-5, 5e-6, 2e-6, 1e-6], bs=64, sbs=256),
    dict(tag="chronos-3-base",   kind="c3", model="amazon/chronos-3-base",   params_m=473,  lr_grid=[5e-6, 2e-6, 1e-6, 5e-7], bs=32, sbs=128),
    dict(tag="chronos-3-large",  kind="c3", model="amazon/chronos-3-large",  params_m=1507, lr_grid=[2e-6, 1e-6, 5e-7, 2e-7], bs=16, sbs=64),
]


def run_spec(spec, bg_pools, seeds, device, record):
    tag, kind, mid = spec["tag"], spec["kind"], spec["model"]
    sub_out = OUT_DIR / tag
    sub_out.mkdir(parents=True, exist_ok=True)
    done_p = sub_out / "summary_all.csv"
    if done_p.exists():
        print(f"=== [Scaling] {tag} already done; loading ===", flush=True)
        return pd.read_csv(done_p)

    print(f"\n=== [Scaling] {tag} ({kind}, ~{spec['params_m']}M params) ===", flush=True)
    # Step 1: <5% drift health-gate LR selection on seed 0
    df0, ser0 = P.build_benchmark(group_seed=0)
    ctx0 = {ds: [ser0[ds][r.series][r.start - P.L: r.start] for r in g.itertuples(index=False)]
            for ds, g in df0[df0.dose == -1].groupby("dataset")}
    ev0 = df0[df0.dose != -1].reset_index(drop=True)
    b_sc0 = (FTS.score_t5_model(mid, ev0, ctx0, ser0, device, bs=spec["sbs"])
             if kind == "t5"
             else FTS.score_quantile_model(kind, mid, ev0, ctx0, ser0, device, bs=spec["sbs"]))

    chosen_lr = None
    for cand_lr in sorted(spec["lr_grid"], reverse=True):
        cfg_c = dict(kind=kind, model=mid, tag=tag, batch_size=spec["bs"],
                     effective_batch_size=64, learning_rate=cand_lr, cooldown_steps=50)
        ckpt_c, _ = FTS.train_one(cfg_c, df0, ser0, bg_pools, sub_out, f"_gate_{cand_lr:.1e}", 0, device, record)
        p_sc0 = (FTS.score_t5_model(str(ckpt_c), ev0, ctx0, ser0, device, bs=spec["sbs"])
                 if kind == "t5"
                 else FTS.score_quantile_model(kind, str(ckpt_c), ev0, ctx0, ser0, device, bs=spec["sbs"]))
        _, _, d0_dr, lo_dr = FTS.summarize_scores(kind, ev0, b_sc0, p_sc0)
        bad_d0 = (-d0_dr) if kind == "t5" else d0_dr
        bad_lo = (-lo_dr) if kind == "t5" else lo_dr
        passed = (bad_d0 <= 0.05) and (np.isnan(bad_lo) or bad_lo <= 0.05)
        print(f"  [gate {tag}] lr={cand_lr:.1e} -> d0={d0_dr:+.4f}, lo={lo_dr:+.4f} (pass={passed})", flush=True)
        shutil.rmtree(ckpt_c.parent, ignore_errors=True)
        if passed:
            chosen_lr = cand_lr
            break
    if chosen_lr is None:
        chosen_lr = min(spec["lr_grid"])
    print(f"  [{tag}] chosen_lr = {chosen_lr:.1e}", flush=True)

    # Measure exact parameter count once
    bk_cnt = FTS.load_backend(kind, mid, "cpu")
    exact_params_m = round(sum(p.numel() for p in bk_cnt["model"].parameters()) / 1e6, 2)
    del bk_cnt

    all_s = []
    for seed in seeds:
        s_csv = sub_out / f"seed_{seed}.csv"
        if s_csv.exists():
            all_s.append(pd.read_csv(s_csv))
            continue
        df, ser = (df0, ser0) if seed == 0 else P.build_benchmark(group_seed=seed)
        ctx = ctx0 if seed == 0 else {ds: [ser[ds][r.series][r.start - P.L: r.start] for r in g.itertuples(index=False)]
                                      for ds, g in df[df.dose == -1].groupby("dataset")}
        ev = ev0 if seed == 0 else df[df.dose != -1].reset_index(drop=True)
        b_sc = b_sc0 if seed == 0 else (
            FTS.score_t5_model(mid, ev, ctx, ser, device, bs=spec["sbs"])
            if kind == "t5"
            else FTS.score_quantile_model(kind, mid, ev, ctx, ser, device, bs=spec["sbs"])
        )
        cfg_s = dict(kind=kind, model=mid, tag=tag, batch_size=spec["bs"],
                     effective_batch_size=64, learning_rate=chosen_lr, cooldown_steps=50)
        ckpt, _ = FTS.train_one(cfg_s, df, ser, bg_pools, sub_out, "exact", seed, device, record)
        p_sc = (FTS.score_t5_model(str(ckpt), ev, ctx, ser, device, bs=spec["sbs"])
                if kind == "t5"
                else FTS.score_quantile_model(kind, str(ckpt), ev, ctx, ser, device, bs=spec["sbs"]))
        _, summ, d0_dr, lo_dr = FTS.summarize_scores(kind, ev, b_sc, p_sc)
        summ["model"] = tag; summ["kind"] = kind; summ["params_m"] = exact_params_m
        summ["seed"] = seed; summ["lr"] = chosen_lr
        summ.to_csv(s_csv, index=False)
        all_s.append(summ)
        # Delete bulky base/large checkpoint weights after scoring to preserve workspace disk!
        shutil.rmtree(ckpt, ignore_errors=True)
        print(f"  [{tag} s{seed}] exact_params={exact_params_m}M drift_d0={d0_dr:+.4f}", flush=True)

    full = pd.concat(all_s, ignore_index=True)
    full.to_csv(done_p, index=False)
    return full


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    seeds = [0, 1]
    cfg = dict(script="src/run_scaling_laws.py", seeds=seeds, out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        bg_pools = P.load_background_pools()
        parts = []
        for spec in MODELS:
            parts.append(run_spec(spec, bg_pools, seeds, device, record))
            full = pd.concat(parts, ignore_index=True)
            full.to_csv(OUT_DIR / "scaling_all.csv", index=False)
            agg = full.groupby(["kind", "model", "params_m", "score", "dose"]).agg(
                auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
                tpr1_mean=("tpr1", "mean"), drift_d0=("drift_d0", "mean"),
            ).reset_index()
            agg.to_csv(OUT_DIR / "scaling_agg.csv", index=False)

        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nScaling laws (T5 + C3, 10 sizes) finished in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
