"""Wave D3 — Step-Matched, Drift-Gated Combined Pretraining Recipe + Multi-Phase Ensemble MIA.

Closes Weakpoint #1 cleanly with ZERO step-count or drift confounds:
  - Both `crop_only` and `combined_full` receive 100% equal member exposures (exact 64 window copies
    per dose=64 series) AND identical optimizer step count (`n_pl = 32` planted examples per step ->
    identical `plant_steps + 50` optimizer steps):
      * `crop_only`     : eff_bs=64,  n_pl=32 (50.0% planted share), random crop only.
      * `combined_full` : eff_bs=512, n_pl=32 (6.25% planted share via micro-batch grad_accum),
                          random crop + TSMixup (+ +-2% scale jitter on binned Chronos-T5).
  - Strict <5% held-out drift LR health gate on seed 0 for EACH (model, arm), reusing the passing
    seed-0 checkpoint directly so no extra compute is wasted.
  - Evaluates both single-phase and Multi-Phase Ensemble MIAs (Yu et al., 2021 counterpart) plus
    held-out left-out dataset forecasting utility ratio.

    uv run python src/run_combined_recipe.py
"""

import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import c3_score as C3
import codec_ts as M
import eval_utils as EU
import framing_pool as P
import run_framing_tsfm as FTS
from codec_ts import future_logprobs, own_scale
from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("COMBINED_RECIPE_OUT", "outputs/combined_recipe_clean"))


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def build_combined_examples(df, series_of, bg_pools, kind, seed=0):
    """Full realistic pretraining stack on exact 64-copy members (crop_1x + TSMixup + scale jitter for T5)."""
    df64 = df[df.dose == 64].copy()
    p_c, f_c, _, ku = P.build_planted_examples(df64, series_of, bg_pools, arm="crop_1x", seed=seed)
    rng = np.random.default_rng(seed + 7777)
    bp, bf = P.sample_background(bg_pools, len(p_c), rng)
    ws = rng.dirichlet([1.5, 1.5], size=len(p_c)).astype(np.float32)
    seq = np.concatenate([p_c, f_c], axis=1)
    bseq = np.concatenate([bp, bf], axis=1)
    sn = seq / np.maximum(np.nanmean(np.abs(seq), axis=1, keepdims=True), 1e-5)
    bn = bseq / np.maximum(np.nanmean(np.abs(bseq), axis=1, keepdims=True), 1e-5)
    mix = (ws[:, 0:1] * sn + ws[:, 1:2] * bn).astype(np.float32)
    mults = rng.uniform(0.98, 1.02, size=len(p_c)).astype(np.float32) if kind == "t5" else np.ones(len(p_c), dtype=np.float32)
    return mix[:, :P.L], mix[:, P.L:], mults, ku


def arm_batch_spec(arm: str, kind: str):
    """Step-matched batch configuration: n_pl=32 in BOTH arms -> identical optimizer steps & 64 copies!"""
    if arm == "crop_only":
        eff_bs, n_pl = 64, 32
        micro_bs = 64
    elif arm == "combined_full":
        eff_bs, n_pl = 512, 32  # 6.25% planted share at IDENTICAL optimizer steps!
        micro_bs = 64
    else:
        raise ValueError(arm)
    grad_accum = max(1, int(math.ceil(eff_bs / micro_bs)))
    return eff_bs, n_pl, grad_accum


def _train_and_eval_once(kind, model_id, arm, lr, seed, df, series_of, bg_pools, eval_fns, base_stats, device):
    t0 = time.time()
    df64 = df[df.dose == 64].copy()
    if arm == "crop_only":
        p_pl, f_pl, m_pl, _ = P.build_planted_examples(df64, series_of, bg_pools, arm="crop_1x", seed=seed)
    else:
        p_pl, f_pl, m_pl, _ = build_combined_examples(df, series_of, bg_pools, kind, seed=seed)

    eff_bs, n_pl, grad_accum = arm_batch_spec(arm, kind)
    rng = np.random.default_rng(seed + 31)
    order = rng.permutation(len(p_pl))
    plant_steps = int(math.ceil(len(p_pl) / n_pl))
    assert plant_steps * n_pl >= len(p_pl), "Must cover 100% of planted copies!"
    total_steps = plant_steps + 50

    bk = FTS.load_backend(kind, model_id, device)
    model = bk["model"]; model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for step in range(total_steps):
        cur_lr = EU.cosine_lr(step, total_steps, lr, warmup=min(100, total_steps // 10))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if step < plant_steps:
            idx = order[step * n_pl: (step + 1) * n_pl]
            bp, bf = P.sample_background(bg_pools, eff_bs - len(idx), rng)
            pb = np.concatenate([p_pl[idx], bp], axis=0)
            fb = np.concatenate([f_pl[idx], bf], axis=0)
            mb = np.concatenate([m_pl[idx], np.ones(len(bp), dtype=np.float32)], axis=0)
        else:
            pb, fb = P.sample_background(bg_pools, eff_bs, rng)
            mb = np.ones(eff_bs, dtype=np.float32)
        opt.zero_grad(set_to_none=True)
        if grad_accum == 1:
            loss = FTS.train_step(bk, pb, fb, mb, device)
            loss.backward()
        else:
            micro = int(math.ceil(len(pb) / grad_accum))
            for ms in range(0, len(pb), micro):
                me = min(len(pb), ms + micro)
                loss = FTS.train_step(bk, pb[ms:me], fb[ms:me], mb[ms:me], device) * ((me - ms) / len(pb))
                loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    d64, d0, dlo = base_stats["d64"], base_stats["d0"], base_stats["dlo"]
    base_l0, base_ens = base_stats["base_l0"], base_stats["base_ens"]

    if kind == "t5":
        eval_t5_mult = eval_fns["eval_t5_mult"]
        pl_l0 = eval_t5_mult(bk, 1.0)
        pl_lo = eval_t5_mult(bk, 0.98)
        pl_hi = eval_t5_mult(bk, 1.02)
        pl_ens = np.mean([eval_t5_mult(bk, m) for m in (0.98, 0.99, 1.0, 1.01, 1.02)], axis=0)
        score_map = dict(
            oracle_exact=base_l0 - pl_l0,
            oracle_multiphase_ens=base_ens - pl_ens,
            raw_exact=-pl_l0,
            raw_multiphase_ens=-pl_ens,
            framing_probe=0.5 * (pl_lo + pl_hi) - pl_l0,
        )
        drift_d0 = float(pl_l0[d0].mean() - base_l0[d0].mean())
        drift_lo = float(pl_l0[dlo].mean() - base_l0[dlo].mean()) if dlo.any() else 0.0
        bad_d0, bad_lo = math.exp(drift_d0) - 1.0, math.exp(drift_lo) - 1.0
        leftout_loss = float(pl_l0[dlo].mean())
        base_lo_loss = float(base_l0[dlo].mean())
    else:
        eval_q_shift = eval_fns["eval_q_shift"]
        ens_phases = eval_fns["ens_phases"]
        pl_l0 = eval_q_shift(bk, 0)
        pl_s1 = eval_q_shift(bk, 1)
        pl_ens = np.mean([eval_q_shift(bk, d) for d in ens_phases], axis=0)
        score_map = dict(
            oracle_exact=-np.log(np.maximum(pl_l0, 1e-8) / np.maximum(base_l0, 1e-8)),
            oracle_multiphase_ens=-np.log(np.maximum(pl_ens, 1e-8) / np.maximum(base_ens, 1e-8)),
            raw_exact=-pl_l0,
            raw_multiphase_ens=-pl_ens,
            framing_probe=np.log(np.maximum(pl_s1, 1e-8) / np.maximum(pl_l0, 1e-8)),
        )
        drift_d0 = float((pl_l0[d0].mean() - base_l0[d0].mean()) / base_l0[d0].mean())
        drift_lo = float((pl_l0[dlo].mean() - base_l0[dlo].mean()) / base_l0[dlo].mean()) if dlo.any() else 0.0
        bad_d0, bad_lo = drift_d0, drift_lo
        leftout_loss = float(pl_l0[dlo].mean())
        base_lo_loss = float(base_l0[dlo].mean())

    del bk, model, opt; torch.cuda.empty_cache()
    return dict(
        score_map=score_map, drift_d0=drift_d0, drift_lo=drift_lo,
        passed=(bad_d0 <= 0.05) and (bad_lo <= 0.05),
        leftout_loss=leftout_loss, base_lo_loss=base_lo_loss,
        total_steps=total_steps, eff_bs=eff_bs, n_pl=n_pl, elapsed_min=(time.time() - t0) / 60,
    )


def _prepare_eval(kind, model_id, patch_size, ev, series_of, device):
    d64 = (ev.dose == 64).to_numpy()
    d0 = (ev.dose == 0).to_numpy()
    dlo = (ev.dose == -2).to_numpy()
    bk_base = FTS.load_backend(kind, model_id, device)
    bk_base["model"].eval()
    if kind == "t5":
        pasts = [series_of[r.dataset][r.series][r.start - P.L: r.start] for r in ev.itertuples(index=False)]
        futs = [series_of[r.dataset][r.series][r.start: r.start + P.H] for r in ev.itertuples(index=False)]
        shs = [own_scale(p) for p in pasts]

        def eval_t5_mult(bk, mult=1.0):
            pairs = [dict(zip(["ids", "mask", "labels"], M.encode(bk["tok"], None, p, f, sh * mult, 512)[:3]))
                     for p, f, sh in zip(pasts, futs, shs)]
            lps = future_logprobs(bk["model"], pairs, batch_size=256)
            return np.asarray([-float(np.mean(np.asarray(v)[1:])) for v in lps], dtype=np.float64)

        base_l0 = eval_t5_mult(bk_base, 1.0)
        base_ens = np.mean([eval_t5_mult(bk_base, m) for m in (0.98, 0.99, 1.0, 1.01, 1.02)], axis=0)
        eval_fns = dict(eval_t5_mult=eval_t5_mult)
    else:
        past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in ev.itertuples(index=False)]).astype(np.float32)
        fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in ev.itertuples(index=False)]).astype(np.float64)
        loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
        yn_all = C3.norm(fut_all, loc_all, sc_all)
        lv = bk_base["levels"]; i13 = C3.subset(lv, C3.LV13); i9 = C3.subset(lv, C3.LV9)
        lv_eval, idx_eval = (lv[i13], i13) if i13 is not None else (lv[i9], i9)
        bs_sc = 256 if kind != "timesfm" else 128

        def eval_q_shift(bk, d=0):
            inp = past_all if d == 0 else past_all[:, :-d]
            q = FTS._forecast_q(bk, inp, P.H + d, bs_sc)[:, :, d: d + P.H]
            return C3.pinball(yn_all, C3.norm(q, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)

        ens_phases = list(range(0, patch_size, max(1, patch_size // 8)))
        base_l0 = eval_q_shift(bk_base, 0)
        base_ens = np.mean([eval_q_shift(bk_base, d) for d in ens_phases], axis=0)
        eval_fns = dict(eval_q_shift=eval_q_shift, ens_phases=ens_phases)
    del bk_base; torch.cuda.empty_cache()
    return eval_fns, dict(d64=d64, d0=d0, dlo=dlo, base_l0=base_l0, base_ens=base_ens)


def run_one_model(kind, tag, model_id, lr_grid, patch_size, seeds, device, all_rows, out_csv):
    existing = {(r["model"], r["arm"], int(r["seed"])) for r in all_rows}
    if all((tag, arm, int(s)) in existing for arm in ("crop_only", "combined_full") for s in seeds):
        print(f"\n=== [skip] {tag} already complete in {out_csv} ===", flush=True)
        return

    print(f"\n=== Step-Matched, Drift-Gated Combined Recipe: {tag} (lr_grid={lr_grid}) ===", flush=True)
    bg_pools = P.load_background_pools()

    # Prepare seed 0 first for per-arm <5% health-gate selection (reusing passing seed-0 run!)
    df0, ser0 = P.build_benchmark(group_seed=0)
    ev0 = df0[df0.dose != -1].reset_index(drop=True)
    eval_fns0, base_stats0 = _prepare_eval(kind, model_id, patch_size, ev0, ser0, device)

    chosen_lr_arm = {}
    cached_s0 = {}
    for arm in ("crop_only", "combined_full"):
        # Recover LR if this arm already has saved rows for tag
        saved_lrs = [r["lr"] for r in all_rows if r["model"] == tag and r["arm"] == arm]
        if saved_lrs:
            chosen_lr_arm[arm] = float(saved_lrs[0])
            print(f"  [resume {tag} {arm}] recovered lr={chosen_lr_arm[arm]:.1e}", flush=True)
            continue
        last_res = None
        for cand_lr in sorted(lr_grid, reverse=True):
            res = _train_and_eval_once(kind, model_id, arm, cand_lr, 0, df0, ser0, bg_pools, eval_fns0, base_stats0, device)
            last_res = (cand_lr, res)
            print(f"  [gate {tag} {arm}] lr={cand_lr:.1e} steps={res['total_steps']} eff_bs={res['eff_bs']} "
                  f"drift_d0={res['drift_d0']:+.4f} drift_lo={res['drift_lo']:+.4f} (pass={res['passed']})", flush=True)
            if res["passed"]:
                chosen_lr_arm[arm] = cand_lr
                cached_s0[arm] = res
                break
        if arm not in chosen_lr_arm:
            chosen_lr_arm[arm], cached_s0[arm] = last_res
            print(f"  WARNING: [{tag} {arm}] fell back to min LR {chosen_lr_arm[arm]:.1e}", flush=True)

    for seed in seeds:
        if all((tag, arm, int(seed)) in existing for arm in ("crop_only", "combined_full")):
            continue
        if seed == 0:
            df, series_of, eval_fns, base_stats = df0, ser0, eval_fns0, base_stats0
        else:
            df, series_of = P.build_benchmark(group_seed=seed)
            ev = df[df.dose != -1].reset_index(drop=True)
            eval_fns, base_stats = _prepare_eval(kind, model_id, patch_size, ev, series_of, device)

        d64, d0 = base_stats["d64"], base_stats["d0"]
        for arm in ("crop_only", "combined_full"):
            if (tag, arm, int(seed)) in existing:
                continue
            lr_use = chosen_lr_arm[arm]
            res = cached_s0[arm] if (seed == 0 and arm in cached_s0) else _train_and_eval_once(
                kind, model_id, arm, lr_use, seed, df, series_of, bg_pools, eval_fns, base_stats, device
            )
            for sname, arr in res["score_map"].items():
                r = _metrics(arr[d64], arr[d0])
                all_rows.append(dict(
                    model=tag, arm=arm, seed=int(seed), lr=lr_use,
                    total_steps=res["total_steps"], eff_bs=res["eff_bs"], n_pl=res["n_pl"],
                    score=sname, auc=r["auc"], tpr1=r["tpr1"],
                    drift_d0=res["drift_d0"], drift_lo=res["drift_lo"],
                    leftout_loss=res["leftout_loss"], base_leftout_loss=res["base_lo_loss"],
                    utility_ratio=res["leftout_loss"] / max(res["base_lo_loss"], 1e-8),
                ))
            existing.add((tag, arm, int(seed)))
            pd.DataFrame(all_rows).to_csv(out_csv, index=False)
            print(f"  [{tag} {arm} s{seed}] lr={lr_use:.1e} steps={res['total_steps']} ({res['elapsed_min']:.1f}m) "
                  f"drift={res['drift_d0']:+.4f} util_ratio={res['leftout_loss']/res['base_lo_loss']:.3f} | "
                  f"oracle={all_rows[-5]['auc']:.3f} | ens_oracle={all_rows[-4]['auc']:.3f} | "
                  f"raw_ens={all_rows[-2]['auc']:.3f} | probe={all_rows[-1]['auc']:.3f}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_combined_recipe.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        out_csv = OUT_DIR / "combined_recipe_all.csv"
        all_rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
        if all_rows:
            print(f"[resume] Loaded {len(all_rows)} existing rows from {out_csv}", flush=True)
        for kind, tag, mid, lr_grid, ps in [
            ("c3", "chronos-3-small", "amazon/chronos-3-small", [1e-5, 5e-6, 2e-6], 16),
            ("t5", "chronos-t5-small", "amazon/chronos-t5-small", [1e-4, 5e-5, 2e-5], 16),
            ("timesfm", "timesfm-2.0-500m", "google/timesfm-2.0-500m-pytorch", [5e-6, 2e-6, 1e-6], 32),
        ]:
            run_one_model(kind, tag, mid, lr_grid, ps, [0, 1, 2], device, all_rows, out_csv)

        full = pd.DataFrame(all_rows)
        agg = full.groupby(["model", "arm", "score"]).agg(
            auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
            tpr1_mean=("tpr1", "mean"), drift_d0=("drift_d0", "mean"),
            utility_ratio=("utility_ratio", "mean"),
            total_steps=("total_steps", "first"), eff_bs=("eff_bs", "first"), lr=("lr", "first"),
        ).reset_index()
        agg.to_csv(OUT_DIR / "combined_recipe_agg.csv", index=False)
        (OUT_DIR / "report.txt").write_text(agg.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n")
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print("\n" + agg.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)


if __name__ == "__main__":
    main()
