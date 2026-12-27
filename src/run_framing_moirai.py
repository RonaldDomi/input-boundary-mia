"""Moirai-1.1-R-base (91M, Salesforce) trainer & period-32 framing-lock scorer for envs/uni2ts.

Uses the exact same universal guaranteed-unseen 2026 benchmark (src/framing_pool.py), hardcoded patch_size = 32
(no auto patch-size drift!), single-variate un-packed tensors, exact continuous mixture NLL (-distr.log_prob),
warmup + cosine decay + 50-step background cooldown, and period-32 split_shift grid {0,1,4,8,16,24,32,48} +
horizon-neutral sawtooth (shift_16 - shift_32).

    CONFIG=jobs/ladder_moirai.json envs/uni2ts/.venv/bin/python src/run_framing_moirai.py
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from uni2ts.model.moirai import MoiraiModule

sys.path.insert(0, str(Path(__file__).resolve().parent))
import framing_pool as P
from eval_utils import auc, cosine_lr
from run_record import RunRecord
from ts_data import download

PATCH = 32
SHIFTS_P32 = [0, 1, 4, 8, 16, 24, 32, 48]
TRIMS = [1, 4, 16, 32]


def _zscore_pair(past_np, fut_np):
    """Standardize (past, fut) by past mean/std so NLL is in a common unit across datasets."""
    loc = np.nanmean(past_np, axis=1, keepdims=True)
    loc = np.nan_to_num(loc, nan=0.0)
    sc = np.sqrt(np.nanmean((past_np - loc) ** 2, axis=1, keepdims=True))
    sc = np.where(~np.isfinite(sc) | (sc < 1e-5), 1.0, sc)
    return ((past_np - loc) / sc).astype(np.float32), ((fut_np - loc) / sc).astype(np.float32)


def make_moirai_batch(past_np, fut_np, device, max_patch=128):
    """Build single-variate un-packed MoiraiModule inputs at fixed PATCH=32.

    past_np: (B, L_p), fut_np: (B, H_f) (both may have lengths not divisible by 32 -> left-pad past, right-pad fut).
    Returns kwargs for MoiraiModule.forward + future target/mask in patched shape.
    """
    B, Lp = past_np.shape
    Hf = fut_np.shape[1]
    pad_l = (-Lp) % PATCH
    pad_r = (-Hf) % PATCH
    n_past = (Lp + pad_l) // PATCH
    n_fut = (Hf + pad_r) // PATCH
    T = n_past + n_fut

    p_pad = np.full((B, n_past * PATCH), np.nan, dtype=np.float32)
    p_pad[:, pad_l:] = past_np
    f_pad = np.full((B, n_fut * PATCH), np.nan, dtype=np.float32)
    f_pad[:, :Hf] = fut_np

    p_obs = np.isfinite(p_pad)
    f_obs = np.isfinite(f_pad)
    p_val = np.where(p_obs, p_pad, 0.0).reshape(B, n_past, PATCH)
    f_val = np.where(f_obs, f_pad, 0.0).reshape(B, n_fut, PATCH)
    p_m = p_obs.reshape(B, n_past, PATCH)
    f_m = f_obs.reshape(B, n_fut, PATCH)

    # Moirai expects future tokens to be masked (0 + unobserved in input) with prediction_mask = True
    target_in = np.zeros((B, T, max_patch), dtype=np.float32)
    obs_in = np.zeros((B, T, max_patch), dtype=bool)
    target_in[:, :n_past, :PATCH] = p_val
    obs_in[:, :n_past, :PATCH] = p_m
    # Ground truth for NLL on future patches
    fut_true = np.zeros((B, n_fut, max_patch), dtype=np.float32)
    fut_true[:, :, :PATCH] = f_val
    fut_mask = np.zeros((B, n_fut, max_patch), dtype=bool)
    fut_mask[:, :, :PATCH] = f_m

    sample_id = torch.ones((B, T), dtype=torch.long, device=device)
    time_id = torch.arange(T, dtype=torch.long, device=device).unsqueeze(0).expand(B, T)
    variate_id = torch.zeros((B, T), dtype=torch.long, device=device)
    pred_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
    pred_mask[:, n_past:] = True
    patch_size = torch.full((B, T), PATCH, dtype=torch.long, device=device)

    return (dict(
        target=torch.tensor(target_in, device=device),
        observed_mask=torch.tensor(obs_in, device=device),
        sample_id=sample_id,
        time_id=time_id,
        variate_id=variate_id,
        prediction_mask=pred_mask,
        patch_size=patch_size,
    ), torch.tensor(fut_true, device=device), torch.tensor(fut_mask, device=device), n_past)


def moirai_nll_per_step(module, past_np, fut_np, device, bs=128):
    """Per-step negative log-likelihood (B, Hf) in Moirai's internal scaled space (scale-free NLL)."""
    max_patch = max(module.patch_sizes)
    Hf = fut_np.shape[1]
    parts = []
    with torch.no_grad():
        for s in range(0, len(past_np), bs):
            e = min(len(past_np), s + bs)
            kw, f_true, f_mask, n_past = make_moirai_batch(past_np[s:e], fut_np[s:e], device, max_patch)
            distr = module(**kw)
            # Evaluate log_prob on full tensor, slice future patches and valid steps [:Hf]
            full_y = kw["target"].clone()
            full_y[:, n_past:] = f_true
            lp = distr.log_prob(full_y)  # (B, T, max_patch)
            nll_fut = -lp[:, n_past:, :PATCH].reshape(e - s, -1)[:, :Hf]
            parts.append(nll_fut.float().cpu().numpy())
    return np.concatenate(parts, axis=0).astype(np.float64)


def train_moirai(model_name, df, series_of, bg_pools, seed, lr, device, bs=64, cooldown=50, eff_bs=None):
    module = MoiraiModule.from_pretrained(model_name).to(device).float()
    module.train()
    max_patch = max(module.patch_sizes)
    past_pl, fut_pl, _, _ = P.build_planted_examples(df, series_of, bg_pools, arm="exact", seed=seed)
    rng = np.random.default_rng(seed + 17)
    order = rng.permutation(len(past_pl))
    eff_bs = bs if eff_bs is None else max(bs, int(eff_bs))
    grad_accum = max(1, int(math.ceil(eff_bs / bs)))
    n_pl = eff_bs // 2
    plant_steps = int(math.ceil(len(past_pl) / n_pl))
    total_steps = plant_steps + cooldown
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=0.01)
    warmup = min(100, max(10, total_steps // 10))
    t0, losses = time.time(), []

    for step in range(total_steps):
        cur_lr = cosine_lr(step, total_steps, lr, warmup=warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if step < plant_steps:
            idx = order[step * n_pl: (step + 1) * n_pl]
            bp, bf = P.sample_background(bg_pools, eff_bs - len(idx), rng)
            p_b = np.concatenate([past_pl[idx], bp], axis=0)
            f_b = np.concatenate([fut_pl[idx], bf], axis=0)
        else:
            p_b, f_b = P.sample_background(bg_pools, eff_bs, rng)

        p_b, f_b = _zscore_pair(p_b, f_b)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        if grad_accum == 1:
            kw, f_true, f_mask, n_past = make_moirai_batch(p_b, f_b, device, max_patch)
            distr = module(**kw)
            full_y = kw["target"].clone()
            full_y[:, n_past:] = f_true
            lp = distr.log_prob(full_y)[:, n_past:]
            loss = -(lp * f_mask.float()).sum() / f_mask.float().sum().clamp(min=1.0)
            loss.backward()
            step_loss = float(loss.detach())
        else:
            micro = int(math.ceil(len(p_b) / grad_accum))
            for ms in range(0, len(p_b), micro):
                me = min(len(p_b), ms + micro)
                w_m = (me - ms) / len(p_b)
                kw, f_true, f_mask, n_past = make_moirai_batch(p_b[ms:me], f_b[ms:me], device, max_patch)
                distr = module(**kw)
                full_y = kw["target"].clone()
                full_y[:, n_past:] = f_true
                lp = distr.log_prob(full_y)[:, n_past:]
                loss = -(lp * f_mask.float()).sum() / f_mask.float().sum().clamp(min=1.0)
                (loss * w_m).backward()
                step_loss += float(loss.detach()) * w_m
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        val = float(step_loss)
        if not np.isfinite(val):
            raise SystemExit(f"Moirai non-finite loss at step {step}")
        losses.append(val)
        if (step + 1) % 300 == 0 or step == total_steps - 1:
            print(f"    [moirai s{seed}] step {step + 1:4d}/{total_steps} lr={cur_lr:.2e} "
                  f"nll={np.mean(losses[-100:]):.4f} ({(time.time() - t0) / 60:.1f}m)", flush=True)
    module.eval()
    return module, (time.time() - t0) / 60


def score_moirai(module, eval_df, series_of, device, bs=128):
    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start]
                         for r in eval_df.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H]
                        for r in eval_df.itertuples(index=False)]).astype(np.float32)
    past_all, fut_all = _zscore_pair(past_all, fut_all)
    out = {}
    nll0 = moirai_nll_per_step(module, past_all, fut_all, device, bs)  # (N, 64)
    out["nll0"] = nll0.mean(1)
    for d in SHIFTS_P32:
        if d == 0:
            continue
        # Feed past[:-d], predict [past[-d:], future], slice future [d : d+64]!
        inp = past_all[:, :-d]
        ext_fut = np.concatenate([past_all[:, -d:], fut_all], axis=1)
        nll_sh = moirai_nll_per_step(module, inp, ext_fut, device, bs)[:, d: d + P.H].mean(1)
        out[f"shift_{d}_diff"] = nll_sh - out["nll0"]  # positive = shifting HURTS (higher NLL)
    for k in TRIMS:
        nll_tr = moirai_nll_per_step(module, past_all[:, k:], fut_all, device, bs).mean(1)
        out[f"trim_{k}_diff"] = nll_tr - out["nll0"]
    return pd.DataFrame(out)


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

        # Optional automatic <5% PPL drift health-gate LR selection on seed 0
        chosen_lr = config.get("learning_rate")
        if config.get("lr_grid") and chosen_lr is None:
            df0, ser0 = P.build_benchmark(group_seed=0, max_per_dataset=config.get("max_per_dataset"))
            ev0 = df0[df0.dose != -1].reset_index(drop=True)
            base_m0 = MoiraiModule.from_pretrained(config["model"]).to(device).float().eval()
            b_sc0 = score_moirai(base_m0, ev0, ser0, device, bs=config.get("score_batch", 128))
            del base_m0; torch.cuda.empty_cache()
            gate_log = []
            for cand_lr in sorted(config["lr_grid"], reverse=True):
                pl_m0, _ = train_moirai(config["model"], df0, ser0, bg_pools, seed=0, lr=cand_lr, device=device,
                                        bs=config.get("batch_size", 64), cooldown=config.get("cooldown_steps", 50),
                                        eff_bs=config.get("effective_batch_size"))
                p_sc0 = score_moirai(pl_m0, ev0, ser0, device, bs=config.get("score_batch", 128))
                del pl_m0; torch.cuda.empty_cache()
                d0 = ev0.dose == 0; lo = ev0.dose == -2
                dr_d0 = float(p_sc0.loc[d0, "nll0"].mean() - b_sc0.loc[d0, "nll0"].mean())
                dr_lo = float(p_sc0.loc[lo, "nll0"].mean() - b_sc0.loc[lo, "nll0"].mean()) if lo.any() else 0.0
                r_d0, r_lo = math.exp(dr_d0), math.exp(dr_lo)
                passed = (r_d0 <= 1.05) and (r_lo <= 1.05)
                gate_log.append(dict(lr=cand_lr, drift_d0=dr_d0, drift_lo=dr_lo, ppl_d0_ratio=r_d0, ppl_lo_ratio=r_lo, passed=passed))
                print(f"  [Moirai health gate] lr={cand_lr:.1e} -> ppl_d0={r_d0:.4f}, ppl_lo={r_lo:.4f} (pass={passed})", flush=True)
                if passed:
                    chosen_lr = cand_lr
                    break
            if chosen_lr is None:
                chosen_lr = min(config["lr_grid"])
            config["learning_rate"] = chosen_lr
            record.note("health_gate_log", gate_log)
            record.note("chosen_lr", chosen_lr)
            (out / "config.json").write_text(json.dumps(config, indent=2))
            print(f"Chosen health-gated Moirai LR: {chosen_lr:.1e}", flush=True)

        all_sum = []
        for seed in config["seeds"]:
            sum_path = out / f"s{seed}" / "summary.csv"
            if sum_path.exists():
                all_sum.append(pd.read_csv(sum_path))
                continue
            (out / f"s{seed}").mkdir(parents=True, exist_ok=True)
            df, series_of = P.build_benchmark(group_seed=seed, max_per_dataset=config.get("max_per_dataset"))
            ev = df[df.dose != -1].reset_index(drop=True)

            base_m = MoiraiModule.from_pretrained(config["model"]).to(device).float().eval()
            b_sc = score_moirai(base_m, ev, series_of, device, bs=config.get("score_batch", 128))
            del base_m; torch.cuda.empty_cache()

            pl_m, tmin = train_moirai(config["model"], df, series_of, bg_pools, seed=seed,
                                      lr=config["learning_rate"], device=device,
                                      bs=config.get("batch_size", 64), cooldown=config.get("cooldown_steps", 50),
                                      eff_bs=config.get("effective_batch_size"))
            p_sc = score_moirai(pl_m, ev, series_of, device, bs=config.get("score_batch", 128))
            del pl_m; torch.cuda.empty_cache()

            M_df = ev[["dataset", "series", "unit", "dose", "snaive"]].reset_index(drop=True).copy()
            scores = {
                "trace_nll_ref": -(p_sc["nll0"] - b_sc["nll0"]),
                "raw_nll": -p_sc["nll0"],
                "sawtooth_16_vs_32": p_sc["shift_16_diff"] - p_sc["shift_32_diff"],
                "sawtooth_16_vs_32_base": b_sc["shift_16_diff"] - b_sc["shift_32_diff"],
            }
            for d in SHIFTS_P32:
                if d == 0:
                    continue
                scores[f"shift_{d}"] = p_sc[f"shift_{d}_diff"]
                scores[f"shift_{d}_base"] = b_sc[f"shift_{d}_diff"]
            for k in TRIMS:
                scores[f"trim_{k}"] = p_sc[f"trim_{k}_diff"]
            for k, v in scores.items():
                M_df[k] = np.asarray(v, dtype=np.float64)

            d0 = M_df.dose == 0; lo = M_df.dose == -2
            drift_d0 = float(p_sc.loc[d0, "nll0"].mean() - b_sc.loc[d0, "nll0"].mean())
            drift_lo = float(p_sc.loc[lo, "nll0"].mean() - b_sc.loc[lo, "nll0"].mean()) if lo.any() else np.nan

            rows = []
            ev_only = M_df[M_df.dose >= 0]
            for sname in scores:
                for dose_k in [1, 4, 16, 64]:
                    per = [auc(g[g.dose == dose_k][sname].dropna(), g[g.dose == 0][sname].dropna())
                           for _, g in ev_only.groupby("dataset")
                           if (g.dose == dose_k).sum() >= 2 and (g.dose == 0).sum() >= 5]
                    m_all = ev_only[ev_only.dose == dose_k][sname].dropna().to_numpy()
                    n_all = ev_only[ev_only.dose == 0][sname].dropna().to_numpy()
                    thr = np.quantile(n_all, 0.99)
                    rows.append(dict(model=config["tag"], seed=seed, score=sname, dose=dose_k,
                                     auc_mean=float(np.mean(per)), auc_pooled=auc(m_all, n_all),
                                     tpr1=float((m_all > thr).mean()), drift_d0=drift_d0, drift_lo=drift_lo))
            summ = pd.DataFrame(rows)
            pq.write_table(pa.Table.from_pandas(M_df, preserve_index=False), out / f"s{seed}" / "scores.parquet")
            summ.to_csv(sum_path, index=False)
            all_sum.append(summ)
            print(f"[moirai s{seed}] drift_d0={drift_d0:+.4f}, drift_lo={drift_lo:+.4f}, train={tmin:.1f}m", flush=True)

        full = pd.concat(all_sum, ignore_index=True)
        full.to_csv(out / "all_summaries.csv", index=False)
        agg = full.groupby(["model", "score", "dose"]).agg(
            auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
            tpr1_mean=("tpr1", "mean"), drift_d0=("drift_d0", "mean"),
            drift_lo=("drift_lo", "mean")).reset_index()
        agg.to_csv(out / "report_agg.csv", index=False)
        piv = agg.pivot(index="score", columns="dose", values="auc_mean")
        piv["d64_tpr1"] = agg[agg.dose == 64].set_index("score")["tpr1_mean"]
        txt = (f"Moirai Patch-32 Report: {config['tag']} (seeds={config['seeds']})\n"
               f"drift_d0={agg.drift_d0.iloc[0]:+.4f}, drift_lo={agg.drift_lo.iloc[0]:+.4f}\n\n"
               + piv.round(3).to_string() + "\n")
        (out / "report.txt").write_text(txt)
        print(txt, flush=True)
    print("done")


if __name__ == "__main__":
    main()
