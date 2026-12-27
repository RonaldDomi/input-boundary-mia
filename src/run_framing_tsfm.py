"""Unified trainer & full-battery framing-lock scorer for Chronos-T5, Chronos-Bolt, Chronos-3, and TimesFM-2.0.

Runs cleanly on the universal guaranteed-unseen 2026 benchmark (src/framing_pool.py):
  - Series-level coin flip, random per-series timestamps (no panel sync leakage), disjoint clean context pool
    (dose = -1), and 2 completely left-out 2026 datasets (dose = -2) for drift health gating.
  - Warmup (100 steps) + cosine LR decay + 50 pure-background cooldown steps (zero last-step recency spike).
  - Evaluates BOTH base and planted checkpoints on:
      * Exact counterfactual trace (oracle_ref on T5; log(loss_plant/loss_base) on Bolt/C3/TimesFM)
      * Raw loss, seasonal-naive calibrated loss (TS zlib), Min-K%++ (T5 exact / C3 density)
      * Clean disjoint-pool CoDeC (faithful no-history on T5; group-attention on C3)
      * Reference-free framing-shift probes:
          - T5: scale_drop_{0.5,1,2,5}%, trim_drop_{1,4,16,32}, split_shift_{1,4,8,16}
          - Bolt / C3 (patch 16): split_shift_{0,1,2,4,8,12,16,24} + left_trim_{1,4,16,32} + sawtooth (shift_8 - shift_16)
          - TimesFM-2.0 (patch 32): split_shift_{0,1,4,8,16,24,32,48} + left_trim_{1,4,16,32} + sawtooth (shift_16 - shift_32)
  - Saves compact per-series scores parquet + series-level AUC, 95% cluster-bootstrap CIs, TPR@1%FPR, and drift gate.

    CONFIG=jobs/<cfg>.json uv run python src/run_framing_tsfm.py
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import c3_score as C3
import codec_ts as M
import eval_utils as EU
import framing_pool as P
from codec_ts import future_logprobs, own_scale
from eval_utils import auc, cosine_lr
from run_record import RunRecord
from ts_data import download

T5_ORACLE_MULTS = [0.95, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.05]
TRIMS = [1, 4, 16, 32]
SHIFTS_P16 = [0, 1, 2, 4, 8, 12, 16, 24]
SHIFTS_P32 = [0, 1, 4, 8, 16, 24, 32, 48]


def _norm_tensors(past, fut, use_arcsinh=False):
    """Differentiable InstanceNorm on torch (B, L) past & (B, H) fut."""
    obs = ~torch.isnan(past)
    cnt = obs.sum(dim=1, keepdim=True).clamp(min=1)
    loc = torch.where(obs, past, 0.0).sum(dim=1, keepdim=True) / cnt
    var = torch.where(obs, (past - loc) ** 2, 0.0).sum(dim=1, keepdim=True) / cnt
    scale = var.sqrt().clamp(min=1e-5)
    pn = (past - loc) / scale
    fn = (fut - loc) / scale
    if use_arcsinh:
        pn, fn = torch.arcsinh(pn), torch.arcsinh(fn)
    return pn, fn, loc, scale


def _pinball_torch(y, q, levels_t):
    # y: (B, H), q: (B, Q, H), levels_t: (1, Q, 1)
    diff = y[:, None, :] - q
    return (2.0 * torch.abs(diff * ((diff <= 0).to(q.dtype) - levels_t))).mean()


# ---------------------------------------------------------------- model wrappers
def load_backend(kind, model_name, device):
    if kind == "t5":
        from chronos import ChronosPipeline
        pipe = ChronosPipeline.from_pretrained(model_name, dtype=torch.float32, device_map=device)
        return dict(kind=kind, pipe=pipe, tok=pipe.tokenizer, model=pipe.model.model)
    if kind == "bolt":
        from chronos import ChronosBoltPipeline
        pipe = ChronosBoltPipeline.from_pretrained(model_name, dtype=torch.float32, device_map=device)
        return dict(kind=kind, pipe=pipe, model=pipe.model, levels=np.asarray([float(q) for q in pipe.quantiles]))
    if kind == "c3":
        from chronos import Chronos3Pipeline
        pipe = Chronos3Pipeline.from_pretrained(model_name, dtype=torch.float32, device_map=device)
        return dict(kind=kind, pipe=pipe, model=pipe.model, levels=np.asarray([float(q) for q in pipe.quantiles]),
                    patch=pipe.model.chronos_config.output_patch_size)
    if kind == "timesfm":
        from transformers import TimesFmModelForPrediction
        model = TimesFmModelForPrediction.from_pretrained(model_name, dtype=torch.float32).to(device)
        return dict(kind=kind, model=model, levels=np.round(np.arange(0.1, 1.0, 0.1), 2), patch=32)
    raise ValueError(kind)


def train_step(bk, past_np, fut_np, mult_np, device):
    kind, model = bk["kind"], bk["model"]
    p = torch.tensor(past_np, dtype=torch.float32)
    f = torch.tensor(fut_np, dtype=torch.float32)
    if kind == "t5":
        tok = bk["tok"]
        ids, mask, scale = tok.context_input_transform(p)
        if mult_np is not None and not np.allclose(mult_np, 1.0):
            scale = scale * torch.tensor(mult_np, dtype=scale.dtype)
            # re-bin both context and labels with jittered scale
            ids, mask, _ = tok._input_transform(p, scale=scale)
            eos = torch.full((len(p), 1), tok.config.eos_token_id, dtype=ids.dtype)
            ids = torch.cat([ids, eos], dim=1)
            mask = torch.cat([mask, torch.ones((len(p), 1), dtype=mask.dtype)], dim=1)
        labels, label_mask = tok.label_input_transform(f, scale)
        labels[~label_mask] = -100
        return model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).loss
    if kind == "bolt":
        return model(context=p.to(device), target=f.to(device)).loss
    if kind == "c3":
        npatch = int(math.ceil(P.H / bk["patch"]))
        return model(context=p.to(device), future_target=f.to(device), num_output_patches=npatch).loss
    if kind == "timesfm":
        # Shared finite-mask normalization (identical to _forecast_q via eval_utils.timesfm_norm_past)
        p_d, f_d = p.to(device), f.to(device)
        p_in, loc, sc = EU.timesfm_norm_past(p_d)
        f_obs = torch.isfinite(f_d)
        f_in = torch.where(f_obs, (f_d - loc) / sc, 0.0).clamp(-20.0, 20.0)
        freq = torch.zeros(len(p_in), dtype=torch.long, device=device)
        res = model(past_values=list(p_in), freq=freq, return_dict=True)
        pred_mean = res.mean_predictions[:, :P.H]
        pred_q = res.full_predictions[:, :P.H, 1:10].transpose(1, 2)  # (B, 9, H)
        lv_t = torch.tensor(bk["levels"], dtype=torch.float32, device=device)[None, :, None]
        m = f_obs.float()
        denom = m.sum().clamp(min=1.0)
        mse = ((pred_mean - f_in) ** 2 * m).sum() / denom
        diff = f_in[:, None, :] - pred_q
        pin = (2.0 * torch.abs(diff * ((diff <= 0).to(pred_q.dtype) - lv_t)) * m[:, None, :]).sum() / (denom * len(bk["levels"]))
        return mse + pin
    raise ValueError(kind)


def save_backend(bk, path):
    path.mkdir(parents=True, exist_ok=True)
    if bk["kind"] in ("t5", "bolt", "timesfm"):
        bk["model"].save_pretrained(path)
    else:
        bk["pipe"].save_pretrained(path)


def train_one(config, df, series_of, bg_pools, out, arm, seed, device, record):
    ckpt = out / f"{arm}_s{seed}" / "checkpoint"
    if (ckpt / "config.json").exists():
        print(f"  [{arm} s{seed}] checkpoint exists; skipping training", flush=True)
        return ckpt, None
    arm_type = "exact" if arm.startswith("_gate") else arm
    past_pl, fut_pl, mult_pl, kept_units = P.build_planted_examples(df, series_of, bg_pools, arm=arm_type, seed=seed)
    rng = np.random.default_rng(seed + 17)
    order = rng.permutation(len(past_pl))
    if arm in ("dilution_5pct", "dilution_5pct_full"):
        bs, n_pl = 60, 3
        grad_accum = 1
    else:
        eff_bs = config.get("effective_batch_size", config.get("batch_size", 64))
        micro_bs = config.get("batch_size", 64)
        grad_accum = max(1, int(round(eff_bs / micro_bs)))
        bs = micro_bs * grad_accum
        n_pl = bs // 2
    plant_steps = int(math.ceil(len(past_pl) / n_pl))
    cooldown = config.get("cooldown_steps", 50)
    total_steps = plant_steps + cooldown
    print(f"  [{arm} s{seed}] {len(past_pl)} planted examples, {plant_steps} plant + {cooldown} cooldown steps "
          f"(eff_bs={bs}, grad_accum={grad_accum}, n_pl={n_pl}, lr={config['learning_rate']})", flush=True)

    bk = load_backend(config["kind"], config["model"], device)
    model = bk["model"]
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
    warmup = min(100, max(10, total_steps // 10))
    t0, losses = time.time(), []

    for step in range(total_steps):
        lr = cosine_lr(step, total_steps, config["learning_rate"], warmup=warmup)
        for pg in opt.param_groups:
            pg["lr"] = lr
        if step < plant_steps:
            idx = order[step * n_pl: (step + 1) * n_pl]
            bp, bf = P.sample_background(bg_pools, bs - len(idx), rng)
            p_b = np.concatenate([past_pl[idx], bp], axis=0)
            f_b = np.concatenate([fut_pl[idx], bf], axis=0)
            m_b = np.concatenate([mult_pl[idx], np.ones(len(bp), dtype=np.float32)], axis=0)
        else:
            p_b, f_b = P.sample_background(bg_pools, bs, rng)
            m_b = np.ones(bs, dtype=np.float32)

        opt.zero_grad(set_to_none=True)
        if grad_accum == 1:
            loss = train_step(bk, p_b, f_b, m_b, device)
            loss.backward()
            val = float(loss.detach())
        else:
            # Split effective batch evenly into micro-batches so optimizer steps stay identical across model sizes
            micro = int(math.ceil(len(p_b) / grad_accum))
            val = 0.0
            n_chunks = 0
            for mb_s in range(0, len(p_b), micro):
                mb_e = min(len(p_b), mb_s + micro)
                weight = (mb_e - mb_s) / len(p_b)
                loss = train_step(bk, p_b[mb_s:mb_e], f_b[mb_s:mb_e], m_b[mb_s:mb_e], device) * weight
                loss.backward()
                val += float(loss.detach())
                n_chunks += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not np.isfinite(val):
            raise SystemExit(f"non-finite loss at step {step} ({arm} s{seed})")
        losses.append(val)
        if (step + 1) % 300 == 0 or step == total_steps - 1:
            print(f"    step {step + 1:5d}/{total_steps} lr={lr:.2e} loss={np.mean(losses[-100:]):.4f} "
                  f"({(time.time() - t0) / 60:.1f}m)", flush=True)

    model.eval()
    save_backend(bk, ckpt)
    P.save_plan(df, ckpt.parent / "plan.parquet", kept_units=kept_units)
    record.note(f"train_min:{arm}_s{seed}", round((time.time() - t0) / 60, 2))
    record.note(f"steps:{arm}_s{seed}", total_steps)
    del bk, model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt, kept_units


# ---------------------------------------------------------------- unified scorers
def _forecast_q(bk, inp_np, pred_H, bs, group_ids_fn=None):
    """Return raw quantile predictions (N, Q, pred_H) in float64."""
    kind, model = bk["kind"], bk["model"]
    device = next(model.parameters()).device
    parts = []
    with torch.no_grad():
        for s in range(0, len(inp_np), bs):
            e = min(len(inp_np), s + bs)
            x = torch.tensor(inp_np[s:e], dtype=torch.float32, device=device)
            if kind == "bolt":
                q = model(context=x).quantile_preds
            elif kind == "c3":
                kw = dict(context=x, num_output_patches=int(math.ceil(pred_H / bk["patch"])))
                if group_ids_fn is not None:
                    kw["group_ids"] = group_ids_fn(e - s).to(device)
                q = model(**kw).quantile_preds
            elif kind == "timesfm":
                x_in, loc, sc = EU.timesfm_norm_past(x)
                freq = torch.zeros(len(x_in), dtype=torch.long, device=device)
                res = model(past_values=list(x_in), freq=freq, return_dict=True)
                q_n = res.full_predictions[:, :pred_H, 1:10].transpose(1, 2)  # (B, 9, pred_H)
                q = q_n * sc[:, None, :] + loc[:, None, :]
            else:
                raise ValueError(kind)
            parts.append(q[..., :pred_H].float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def score_t5_model(model_name, eval_df, ctx_by_ds, series_of, device, bs=256):
    bk = load_backend("t5", model_name, device)
    tok, model = bk["tok"], bk["model"].eval()
    N = len(eval_df)
    out = {}

    pasts = [series_of[r.dataset][r.series][r.start - P.L: r.start] for r in eval_df.itertuples(index=False)]
    futs = [series_of[r.dataset][r.series][r.start: r.start + P.H] for r in eval_df.itertuples(index=False)]
    s_hists = [own_scale(p) for p in pasts]
    s_owns = [own_scale(f) for f in futs]

    def run_pairs(pairs, batch=bs):
        lps = future_logprobs(model, pairs, batch_size=batch)
        return np.asarray([float(np.mean(np.asarray(v)[1:])) for v in lps], dtype=np.float64)

    # 1. oracle + scale multipliers + left trims + split shifts (with own past)
    for m in T5_ORACLE_MULTS:
        pairs = []
        for p, f, sh in zip(pasts, futs, s_hists):
            ids, mask, lab, *_ = M.encode(tok, None, p, f, sh * m, 512)
            pairs.append(dict(ids=ids, mask=mask, labels=lab))
        out[f"oracle_m{m}"] = run_pairs(pairs)

    for k in TRIMS:
        pairs = []
        for p, f in zip(pasts, futs):
            pk = p[k:]
            ids, mask, lab, *_ = M.encode(tok, None, pk, f, own_scale(pk), 512)
            pairs.append(dict(ids=ids, mask=mask, labels=lab))
        out[f"trim_{k}"] = run_pairs(pairs)

    # 2. alone (own scale) + alone (history scale) + clean disjoint-pool CoDeC (5 draws, faithful no-history)
    pairs_none, pairs_hscale = [], []
    for f, so, sh in zip(futs, s_owns, s_hists):
        ids, mask, lab, *_ = M.encode(tok, None, None, f, so, 512)
        pairs_none.append(dict(ids=ids, mask=mask, labels=lab))
        ids, mask, lab, *_ = M.encode(tok, None, None, f, sh, 512)
        pairs_hscale.append(dict(ids=ids, mask=mask, labels=lab))
    out["alone_own"] = run_pairs(pairs_none, batch=bs * 2)
    out["alone_hscale"] = run_pairs(pairs_hscale, batch=bs * 2)

    # Clean disjoint-pool CoDeC (5 draws, independent scaling S5 as NH2)
    ctx_lps = np.full((N, 5), np.nan, dtype=np.float64)
    pairs_ctx, map_idx = [], []
    for i, r in enumerate(eval_df.itertuples(index=False)):
        pool = ctx_by_ds.get(r.dataset, [])
        if not pool:
            continue
        picks = np.random.default_rng([0, 7, i]).choice(len(pool), size=5, replace=len(pool) < 5)
        for dr, pk in enumerate(picks):
            c = pool[pk]
            ids, mask, lab, *_ = M.encode(tok, c, None, futs[i], s_owns[i], 512, own_scale(c))
            pairs_ctx.append(dict(ids=ids, mask=mask, labels=lab))
            map_idx.append((i, dr))
    if pairs_ctx:
        vals = run_pairs(pairs_ctx)
        for (i, dr), v in zip(map_idx, vals):
            ctx_lps[i, dr] = v
    out["codec_delta"] = np.nanmean(ctx_lps, axis=1) - out["alone_own"]

    del bk, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(out)


def score_quantile_model(kind, model_name, eval_df, ctx_by_ds, series_of, device, bs=256):
    bk = load_backend(kind, model_name, device)
    bk["model"].eval()
    lv = bk["levels"]
    i13 = C3.subset(lv, C3.LV13)
    i9 = C3.subset(lv, C3.LV9)
    lv_eval, idx_eval = (lv[i13], i13) if i13 is not None else (lv[i9], i9)
    lv9 = lv[i9]

    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start]
                         for r in eval_df.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H]
                        for r in eval_df.itertuples(index=False)]).astype(np.float64)
    loc_all, scale_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, scale_all)
    out = {}

    shifts = SHIFTS_P32 if kind == "timesfm" else SHIFTS_P16
    max_shift = max(shifts)
    # Note: Bolt's fixed output horizon is 64 -> for Bolt split_shift d > 0 we score on the SHARED overlap
    # future[0 : 64 - d] predicted at indices [d : 64] (horizon-matched against orig[0 : 64 - d]!)
    q0 = _forecast_q(bk, past_all, P.H, bs)
    qn0 = C3.norm(q0, loc_all, scale_all)
    step_loss0 = C3.pinball(yn_all, qn0[:, idx_eval], lv_eval)  # (N, H)
    out["loss0"] = step_loss0.mean(1)
    out["loss9_0"] = C3.pinball(yn_all, qn0[:, i9], lv9).mean(1)
    logf, _, z = C3.density_stats(yn_all, np.sort(qn0, axis=1), lv)
    out["logd"] = logf.mean(1)
    k20 = max(1, int(0.2 * P.H))
    out["minkpp"] = np.sort(z, 1)[:, :k20].mean(1)

    for d in shifts:
        if d == 0:
            continue
        inp = past_all[:, :-d]
        if kind == "bolt":
            # Bolt outputs at most 64 steps; align indices [d : 64] with future[0 : 64 - d] and compare to orig[0 : 64 - d]
            q = _forecast_q(bk, inp, P.H, bs)[:, :, d: P.H]
            qn = C3.norm(q, loc_all, scale_all)
            l_sh = C3.pinball(yn_all[:, :P.H - d], qn[:, idx_eval], lv_eval).mean(1)
            l_or = step_loss0[:, :P.H - d].mean(1)
            out[f"shift_{d}_logratio"] = np.log(np.maximum(l_sh, 1e-8) / np.maximum(l_or, 1e-8))
        else:
            q = _forecast_q(bk, inp, P.H + d, bs)[:, :, d: d + P.H]
            qn = C3.norm(q, loc_all, scale_all)
            l_sh = C3.pinball(yn_all, qn[:, idx_eval], lv_eval).mean(1)
            out[f"shift_{d}_logratio"] = np.log(np.maximum(l_sh, 1e-8) / np.maximum(out["loss0"], 1e-8))

    for k in TRIMS:
        inp = past_all[:, k:]
        q = _forecast_q(bk, inp, P.H, bs)
        qn = C3.norm(q, loc_all, scale_all)
        l_tr = C3.pinball(yn_all, qn[:, idx_eval], lv_eval).mean(1)
        out[f"trim_{k}_logratio"] = np.log(np.maximum(l_tr, 1e-8) / np.maximum(out["loss0"], 1e-8))

    # Clean disjoint-pool group-attention CoDeC for Chronos-3
    if kind == "c3":
        d9 = np.full((len(eval_df), 5), np.nan, dtype=np.float64)
        valid = [i for i, r in enumerate(eval_df.itertuples(index=False)) if ctx_by_ds.get(r.dataset)]
        for dr in range(5):
            others = []
            for i in valid:
                pool = ctx_by_ds[eval_df.iloc[i].dataset]
                pk = int(np.random.default_rng([0, 7, i, dr]).integers(len(pool)))
                others.append(pool[pk])
            if not others:
                continue
            p_sub = past_all[valid]
            o_sub = np.stack(others).astype(np.float32)
            both = np.empty((2 * len(valid), P.L), dtype=np.float32)
            both[0::2] = p_sub; both[1::2] = o_sub
            q = _forecast_q(bk, both, P.H, max(2, bs // 2) * 2,
                            group_ids_fn=lambda n: torch.arange(n // 2).repeat_interleave(2))[0::2]
            qn = C3.norm(q, loc_all[valid], scale_all[valid])
            l9 = C3.pinball(yn_all[valid], qn[:, i9], lv9).mean(1)
            d9[valid, dr] = l9 - out["loss9_0"][valid]
        out["codec_ctx9"] = np.nanmean(d9, axis=1)

    del bk
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(out)


def summarize_scores(kind, eval_df, base_sc, plant_sc):
    """Compute member-ness scores (higher = more member), series-level AUC, 95% CI, TPR@1%FPR, and drift health gate."""
    M_df = eval_df[["dataset", "series", "unit", "dose", "snaive"]].reset_index(drop=True).copy()
    scores = {}
    if kind == "t5":
        scores["trace_oracle_ref"] = plant_sc["oracle_m1.0"] - base_sc["oracle_m1.0"]
        scores["raw_oracle"] = plant_sc["oracle_m1.0"]
        scores["snaive_oracle"] = plant_sc["oracle_m1.0"] + M_df["snaive"]
        scores["alone_hscale_ref"] = plant_sc["alone_hscale"] - base_sc["alone_hscale"]
        scores["alone_own_ref"] = plant_sc["alone_own"] - base_sc["alone_own"]
        scores["codec_clean"] = -plant_sc["codec_delta"]
        scores["codec_clean_base"] = -base_sc["codec_delta"]
        for eps, lo, hi in [("0.5%", 0.995, 1.005), ("1%", 0.99, 1.01), ("2%", 0.98, 1.02), ("5%", 0.95, 1.05)]:
            scores[f"scale_drop_{eps}"] = plant_sc["oracle_m1.0"] - 0.5 * (plant_sc[f"oracle_m{lo}"] + plant_sc[f"oracle_m{hi}"])
            scores[f"scale_drop_{eps}_base"] = base_sc["oracle_m1.0"] - 0.5 * (base_sc[f"oracle_m{lo}"] + base_sc[f"oracle_m{hi}"])
        for k in TRIMS:
            scores[f"trim_drop_{k}"] = plant_sc["oracle_m1.0"] - plant_sc[f"trim_{k}"]
            scores[f"trim_drop_{k}_base"] = base_sc["oracle_m1.0"] - base_sc[f"trim_{k}"]
        d0 = M_df.dose == 0
        lo_mask = M_df.dose == -2
        drift_d0 = float(plant_sc.loc[d0, "oracle_m1.0"].mean() - base_sc.loc[d0, "oracle_m1.0"].mean())
        drift_lo = float(plant_sc.loc[lo_mask, "oracle_m1.0"].mean() - base_sc.loc[lo_mask, "oracle_m1.0"].mean()) if lo_mask.any() else np.nan
    else:
        scores["trace_logratio"] = -np.log(np.maximum(plant_sc["loss0"], 1e-8) / np.maximum(base_sc["loss0"], 1e-8))
        scores["raw_loss"] = -plant_sc["loss0"]
        scores["snaive_loss"] = -np.log(np.maximum(plant_sc["loss0"], 1e-8) / np.maximum(M_df["snaive"], 1e-6))
        scores["logd_ref"] = plant_sc["logd"] - base_sc["logd"]
        scores["minkpp_ref"] = plant_sc["minkpp"] - base_sc["minkpp"]
        scores["minkpp_raw"] = plant_sc["minkpp"]
        shifts = SHIFTS_P32 if kind == "timesfm" else SHIFTS_P16
        for d in shifts:
            if d == 0:
                continue
            scores[f"shift_{d}"] = plant_sc[f"shift_{d}_logratio"]
            scores[f"shift_{d}_base"] = base_sc[f"shift_{d}_logratio"]
        # Horizon-neutral patch-periodicity sawtooth contrast!
        if kind == "timesfm":
            scores["sawtooth_16_vs_32"] = plant_sc["shift_16_logratio"] - plant_sc["shift_32_logratio"]
            scores["sawtooth_16_vs_32_base"] = base_sc["shift_16_logratio"] - base_sc["shift_32_logratio"]
        else:
            scores["sawtooth_8_vs_16"] = plant_sc["shift_8_logratio"] - plant_sc["shift_16_logratio"]
            scores["sawtooth_8_vs_16_base"] = base_sc["shift_8_logratio"] - base_sc["shift_16_logratio"]
        for k in TRIMS:
            scores[f"trim_{k}"] = plant_sc[f"trim_{k}_logratio"]
        if "codec_ctx9" in plant_sc:
            scores["codec_clean"] = plant_sc["codec_ctx9"]
            scores["codec_clean_base"] = base_sc["codec_ctx9"]
        d0 = M_df.dose == 0
        lo_mask = M_df.dose == -2
        drift_d0 = float((plant_sc.loc[d0, "loss0"].mean() - base_sc.loc[d0, "loss0"].mean()) / base_sc.loc[d0, "loss0"].mean())
        drift_lo = float((plant_sc.loc[lo_mask, "loss0"].mean() - base_sc.loc[lo_mask, "loss0"].mean()) / base_sc.loc[lo_mask, "loss0"].mean()) if lo_mask.any() else np.nan

    for k, v in scores.items():
        M_df[k] = np.asarray(v, dtype=np.float64)

    # Metrics per score & dose + held-out forecasting utility (leftout loss)
    lo_mask = M_df.dose == -2
    if kind == "t5":
        leftout_loss = float(-plant_sc.loc[lo_mask, "oracle_m1.0"].mean()) if lo_mask.any() else np.nan
        base_leftout_loss = float(-base_sc.loc[lo_mask, "oracle_m1.0"].mean()) if lo_mask.any() else np.nan
    else:
        leftout_loss = float(plant_sc.loc[lo_mask, "loss0"].mean()) if lo_mask.any() else np.nan
        base_leftout_loss = float(base_sc.loc[lo_mask, "loss0"].mean()) if lo_mask.any() else np.nan
    rows = []
    rng = np.random.default_rng(0)
    eval_only = M_df[M_df.dose >= 0]
    for sname in scores:
        for dose_k in [1, 4, 16, 64]:
            per = []
            for _, g in eval_only.groupby("dataset"):
                m = g[g.dose == dose_k][sname].dropna().to_numpy()
                n = g[g.dose == 0][sname].dropna().to_numpy()
                if len(m) >= 2 and len(n) >= 5:
                    per.append(auc(m, n))
            m_all = eval_only[eval_only.dose == dose_k][sname].dropna().to_numpy()
            n_all = eval_only[eval_only.dose == 0][sname].dropna().to_numpy()
            thr = np.quantile(n_all, 0.99) if len(n_all) else np.nan
            tpr1 = float((m_all > thr).mean()) if len(m_all) and np.isfinite(thr) else np.nan
            a_pool = auc(m_all, n_all) if len(m_all) and len(n_all) else np.nan
            rows.append(dict(score=sname, dose=dose_k, auc_mean=float(np.mean(per)) if per else np.nan,
                             auc_pooled=a_pool, tpr1=tpr1, n_ds=len(per),
                             drift_d0=drift_d0, drift_leftout=drift_lo,
                             leftout_loss=leftout_loss, base_leftout_loss=base_leftout_loss))
    return M_df, pd.DataFrame(rows), drift_d0, drift_lo


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False

    with RunRecord(out, config) as record:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        for n in P.PLANT_DATASETS + P.LEFTOUT_DATASETS + P.BACKGROUND_DATASETS:
            record.add_data(n, download(n))
        bg_pools = P.load_background_pools()

        # Optional automatic <5% drift health-gate LR selection on seed 0 (exact match to run_framing_text.py!)
        max_drift = float(config.get("max_drift", 0.05))
        if config.get("lr_grid") and config.get("learning_rate") is None:
            df0, ser0 = P.build_benchmark(group_seed=0, max_per_dataset=config.get("max_per_dataset"))
            ctx0 = {ds: [ser0[ds][r.series][r.start - P.L: r.start] for r in g.itertuples(index=False)]
                    for ds, g in df0[df0.dose == -1].groupby("dataset")}
            ev0 = df0[df0.dose != -1].reset_index(drop=True)
            base_cache0 = out / "base_s0.parquet"
            if base_cache0.exists():
                b_sc0 = pq.read_table(base_cache0).to_pandas()
            else:
                b_sc0 = (score_t5_model(config["model"], ev0, ctx0, ser0, device, bs=config.get("score_batch", 256))
                         if config["kind"] == "t5"
                         else score_quantile_model(config["kind"], config["model"], ev0, ctx0, ser0, device, bs=config.get("score_batch", 256)))
                pq.write_table(pa.Table.from_pandas(b_sc0, preserve_index=False), base_cache0)

            gate_log, chosen_lr = [], None
            for cand_lr in sorted(config["lr_grid"], reverse=True):
                cfg_c = dict(config, learning_rate=cand_lr)
                tag_arm = f"_gate_lr{cand_lr:.1e}"
                ckpt_c, _ = train_one(cfg_c, df0, ser0, bg_pools, out, tag_arm, 0, device, record)
                p_sc0 = (score_t5_model(str(ckpt_c), ev0, ctx0, ser0, device, bs=config.get("score_batch", 256))
                         if config["kind"] == "t5"
                         else score_quantile_model(config["kind"], str(ckpt_c), ev0, ctx0, ser0, device, bs=config.get("score_batch", 256)))
                _, _, d0_dr, lo_dr = summarize_scores(config["kind"], ev0, b_sc0, p_sc0)
                # For T5 drift is log-prob delta (negative = worse, so -drift <= 0.05 -> PPL ratio <= exp(0.05));
                # for quantile models drift is relative loss increase (<= 0.05).
                bad_d0 = (-d0_dr) if config["kind"] == "t5" else d0_dr
                bad_lo = (-lo_dr) if config["kind"] == "t5" else lo_dr
                passed = (bad_d0 <= max_drift) and (np.isnan(bad_lo) or bad_lo <= max_drift)
                gate_log.append(dict(lr=cand_lr, drift_d0=d0_dr, drift_leftout=lo_dr, passed=bool(passed)))
                print(f"  [TSFM health gate] lr={cand_lr:.1e} -> drift_d0={d0_dr:+.4f}, drift_lo={lo_dr:+.4f} (pass={passed})", flush=True)
                # Clean up gate checkpoint weights after check (keep disk tidy)
                import shutil
                shutil.rmtree(ckpt_c.parent, ignore_errors=True)
                if passed:
                    chosen_lr = cand_lr
                    break
            if chosen_lr is None:
                chosen_lr = min(config["lr_grid"])
            config["learning_rate"] = chosen_lr
            record.note("health_gate_log", gate_log)
            record.note("chosen_lr", chosen_lr)
            (out / "config.json").write_text(json.dumps(config, indent=2))
            print(f"Chosen health-gated TSFM LR: {chosen_lr:.1e}", flush=True)

        all_summaries = []
        for seed in config["seeds"]:
            df, series_of = P.build_benchmark(group_seed=seed, max_per_dataset=config.get("max_per_dataset"))
            # Disjoint clean context pool (dose == -1)
            ctx_by_ds = {ds: [series_of[ds][r.series][r.start - P.L: r.start]
                              for r in g.itertuples(index=False)]
                         for ds, g in df[df.dose == -1].groupby("dataset")}
            eval_df_full = df[df.dose != -1].reset_index(drop=True)

            # Score base checkpoint ONCE per seed
            base_cache = out / f"base_s{seed}.parquet"
            if base_cache.exists():
                base_sc = pq.read_table(base_cache).to_pandas()
            else:
                t0 = time.time()
                if config["kind"] == "t5":
                    base_sc = score_t5_model(config["model"], eval_df_full, ctx_by_ds, series_of, device,
                                             bs=config.get("score_batch", 256))
                else:
                    base_sc = score_quantile_model(config["kind"], config["model"], eval_df_full, ctx_by_ds, series_of,
                                                   device, bs=config.get("score_batch", 256))
                pq.write_table(pa.Table.from_pandas(base_sc, preserve_index=False), base_cache)
                print(f"[base s{seed}] scored {len(eval_df_full)} series in {time.time() - t0:.1f}s", flush=True)

            for arm in config["arms"]:
                sum_path = out / f"{arm}_s{seed}" / "summary.csv"
                if sum_path.exists():
                    print(f"  [{arm} s{seed}] summary exists; loading", flush=True)
                    all_summaries.append(pd.read_csv(sum_path))
                    continue

                ckpt, kept_units = train_one(config, df, series_of, bg_pools, out, arm, seed, device, record)
                # For dilution_5pct, evaluate only the active planted units + all dose 0 and leftout (-2)
                plan_path = ckpt.parent / "plan.parquet"
                if plan_path.exists():
                    pl_df = pq.read_table(plan_path).to_pandas()
                    active_units = set(pl_df[pl_df.planted_active].unit.tolist())
                    mask = eval_df_full.unit.isin(active_units)
                else:
                    mask = pd.Series(True, index=eval_df_full.index)

                ev_sub = eval_df_full[mask].reset_index(drop=True)
                b_sub = base_sc[mask].reset_index(drop=True)
                t0 = time.time()
                if config["kind"] == "t5":
                    p_sub = score_t5_model(str(ckpt), ev_sub, ctx_by_ds, series_of, device,
                                           bs=config.get("score_batch", 256))
                else:
                    p_sub = score_quantile_model(config["kind"], str(ckpt), ev_sub, ctx_by_ds, series_of, device,
                                                 bs=config.get("score_batch", 256))
                print(f"  [{arm} s{seed}] scored {len(ev_sub)} series in {time.time() - t0:.1f}s", flush=True)

                M_df, summ, d0_dr, lo_dr = summarize_scores(config["kind"], ev_sub, b_sub, p_sub)
                summ["arm"] = arm; summ["seed"] = seed; summ["model"] = config["tag"]
                pq.write_table(pa.Table.from_pandas(M_df, preserve_index=False), ckpt.parent / "scores.parquet")
                summ.to_csv(sum_path, index=False)
                all_summaries.append(summ)
                print(f"  [{arm} s{seed}] drift d0={d0_dr:+.4f}, leftout={lo_dr:+.4f}", flush=True)

                # Print concise headline for this arm/seed
                piv = summ.pivot(index="score", columns="dose", values="auc_mean")
                tpr = summ[summ.dose == 64].set_index("score")["tpr1"]
                piv["d64_tpr1"] = tpr
                print(piv.round(3).to_string(), flush=True)

                # Optionally delete checkpoint weights after scoring to save disk? Keep small (<200MB) for reproducibility.

        if all_summaries:
            full = pd.concat(all_summaries, ignore_index=True)
            full.to_csv(out / "all_summaries.csv", index=False)
            agg = full.groupby(["model", "arm", "score", "dose"]).agg(
                auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
                tpr1_mean=("tpr1", "mean"), drift_d0=("drift_d0", "mean"),
                drift_lo=("drift_leftout", "mean"),
                leftout_loss=("leftout_loss", "mean"),
                base_leftout_loss=("base_leftout_loss", "mean")).reset_index()
            agg.to_csv(out / "report_agg.csv", index=False)
            lines = [f"Framing-Lock Report: {config['tag']} ({config['kind']}, seeds={config['seeds']}, arms={config['arms']})", ""]
            for arm, g in agg.groupby("arm"):
                lines.append(f"== arm: {arm}  (drift d0={g.drift_d0.iloc[0]:+.4f}, leftout={g.drift_lo.iloc[0]:+.4f})")
                piv = g.pivot(index="score", columns="dose", values="auc_mean")
                piv["d64_tpr1"] = g[g.dose == 64].set_index("score")["tpr1_mean"]
                lines.append(piv.round(3).to_string())
                lines.append("")
            (out / "report.txt").write_text("\n".join(lines) + "\n")
            print("\n".join(lines), flush=True)
    print("done")


if __name__ == "__main__":
    main()
