"""Wave D4 — Mechanistic Dissection, Architectural Fix, Unlearning Bypass & Inference-Time Shift Shield.

Answers four high-impact mechanistic and security questions:
  1. Layer-by-Layer Representation Comb (Chronos-3):
       Hooks every transformer layer l=0..L-1 and measures L2 distance ||h_l(shift_0) - h_l(shift_d)||
       across d in [0..32] for members vs non-members -> pinpoints WHERE inside the Transformer
       the framing lock is created and where it snaps back at d=16, 32!
  2. Parameter-Efficient Fine-Tuning (LoRA) & Freeze-Stem Ablation (Chronos-3):
       - LoRA-style low-rank adapters (rank=16 on attention Q/K/V/O projections only, patch stem frozen!):
         proves whether enterprise LoRA fine-tuning STILL creates the exact period-16 framing lock!
       - Freeze-backbone (train ONLY patch stem + output head): tests whether stem alone stores it.
  3. Architectural Fix From Scratch (Overlapping Conv Stem vs Non-Overlapping Patch-16 Stem):
       Trains our 19M FromScratchPatchedTSFM with a smooth overlapping convolutional stem
       (Conv1d kernel=32 stride=4 + Conv1d kernel=8 stride=4, total stride 16 with 2x overlap!)
       under FIXED-WINDOW training across 2 seeds -> tests whether overlapping convolutions break
       or dampen the period-16 framing lock by architecture alone!
  4. Security Consequences (Unlearning Bypass & Zero-Cost Inference-Time Shift Shield):
       - Targeted Unlearning Bypass: unlearn memorized Chronos-3 windows at Shift 0 (gradient ascent
         on exact window until Shift-0 loss rises to non-member level), then probe Shift +16 -> does
         suppressed memory resurface on the re-aligned patch grid?
       - Zero-Cost Inference-Time Shift Shield: measure exact forecasting MAE/pinball cost vs MIA AUC
         collapse when an API drops u ~ Unif[1..15] random steps (Chronos-3) or jitters scale +-1% (T5).

    uv run python src/run_mech_and_security.py
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import c3_score as C3
import framing_pool as P
import run_framing_tsfm as FTS
import run_from_scratch as FS
from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("MECH_SEC_OUT", "outputs/mech_and_security"))


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def _balanced_sub(df, n_each=150):
    rng = np.random.default_rng(42)
    m = df[df.dose == 64]; n = df[df.dose == 0]
    if len(m) > n_each: m = m.iloc[rng.choice(len(m), n_each, replace=False)]
    if len(n) > n_each: n = n.iloc[rng.choice(len(n), n_each, replace=False)]
    return pd.concat([m, n], ignore_index=True)


# ==============================================================================
# PART 1: LAYER-BY-LAYER REPRESENTATION COMB (CHRONOS-3)
# ==============================================================================
@torch.no_grad()
def run_layer_comb(df, series_of, device):
    print("\n=== [Mech 1/4] Layer-by-Layer Representation Comb (Chronos-3) ===", flush=True)
    ckpt = Path("outputs/gated_ladder_c3/exact_s0/checkpoint")
    if not (ckpt / "config.json").exists():
        ckpt = Path("outputs/ladder_c3/exact_s0/checkpoint")
    sub = _balanced_sub(df, n_each=120)
    is_mem = (sub.dose == 64).to_numpy()
    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start]
                         for r in sub.itertuples(index=False)]).astype(np.float32)

    bk = FTS.load_backend("c3", str(ckpt), device)
    model = bk["model"].eval()
    bk_base = FTS.load_backend("c3", "amazon/chronos-3-small", device)
    base_model = bk_base["model"].eval()
    blocks = list(model.encoder.block)
    base_blocks = list(base_model.encoder.block)
    print(f"  Chronos-3 encoder has {len(blocks)} transformer layers (counterfactual planted-vs-base alignment!)", flush=True)

    def get_layer_reps(mod_obj, blk_list, shift_d):
        inp = past_all if shift_d == 0 else past_all[:, :-shift_d]
        n_out = int(math.ceil((P.H + shift_d) / 16))
        reps = [[] for _ in blk_list]
        hooks = []
        for li, blk in enumerate(blk_list):
            def _mk(idx):
                def _hook(mod, i, out):
                    h = out[0] if isinstance(out, tuple) else out  # (B, T, D)
                    # Mean over the fixed 4 future-horizon output patches (constant cardinality across all shifts!)
                    reps[idx].append(h[:, -4:, :].float().mean(dim=1).cpu().numpy())
                return _hook
            hooks.append(blk.register_forward_hook(_mk(li)))
        try:
            for s in range(0, len(inp), 64):
                x = torch.tensor(inp[s: s + 64], dtype=torch.float32, device=device)
                mod_obj(context=x, num_output_patches=n_out)
        finally:
            for hk in hooks:
                hk.remove()
        return [np.concatenate(r, axis=0) for r in reps]

    # At each shift d, compare planted(d) vs base(d) on the EXACT SAME input & token positions (zero alignment confound!)
    rows = []
    for d in [0, 1, 4, 8, 12, 16, 24, 32]:
        reps_pl = get_layer_reps(model, blocks, d)
        reps_bs = get_layer_reps(base_model, base_blocks, d)
        for li in range(len(blocks)):
            hb, hp = reps_bs[li], reps_pl[li]
            dist = np.linalg.norm(hp - hb, axis=1) / np.maximum(np.linalg.norm(hb, axis=1), 1e-6)
            r = _metrics(dist[is_mem], dist[~is_mem])
            rows.append(dict(
                layer=li, shift=d,
                mem_dist=float(dist[is_mem].mean()), non_dist=float(dist[~is_mem].mean()),
                dist_ratio=float(dist[is_mem].mean() / max(dist[~is_mem].mean(), 1e-8)),
                rep_jump_auc=r["auc"], rep_jump_tpr1=r["tpr1"],
            ))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "layer_comb_c3.csv", index=False)
    piv = res.pivot(index="layer", columns="shift", values="rep_jump_auc")
    print("  Layer-by-layer counterfactual rep-shift AUC (rows=layer, cols=shift):\n" + piv.round(3).to_string(), flush=True)
    del bk, model, bk_base, base_model; torch.cuda.empty_cache()
    return res


# ==============================================================================
# PART 2: LoRA (RANK 16, FROZEN STEM) VS FREEZE-BACKBONE VS FULL FINE-TUNING
# ==============================================================================
class LoRALinear(nn.Module):
    def __init__(self, orig: nn.Linear, r=16, alpha=32.0):
        super().__init__()
        self.orig = orig
        for p in self.orig.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, orig.in_features) * (1.0 / math.sqrt(orig.in_features)))
        self.B = nn.Parameter(torch.zeros(orig.out_features, r))

    def forward(self, x):
        return self.orig(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def inject_lora_c3(model, r=16):
    for p in model.parameters():
        p.requires_grad = False
    n_inj = 0
    for blk in model.encoder.block:
        # Chronos-3 time self-attention layer: blk.layer[0].self_attention.{q,k,v,o}
        for layer in blk.layer:
            attn = getattr(layer, "self_attention", None)
            if attn is not None:
                for name in ("q", "k", "v", "o"):
                    lin = getattr(attn, name, None)
                    if isinstance(lin, nn.Linear):
                        setattr(attn, name, LoRALinear(lin, r=r, alpha=2.0 * r).to(lin.weight.device))
                        n_inj += 1
    return n_inj


def run_lora_ablation(df, series_of, bg_pools, device):
    print("\n=== [Mech 2/4] LoRA (Frozen Patch Stem) vs Stem-Only Fine-Tuning (Chronos-3) ===", flush=True)
    sub = _balanced_sub(df, n_each=150)
    is_mem = (sub.dose == 64).to_numpy()
    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]).astype(np.float64)
    loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, sc_all)

    bk_base = FTS.load_backend("c3", "amazon/chronos-3-small", device)
    lv = bk_base["levels"]; i13 = C3.subset(lv, C3.LV13); lv_eval, idx_eval = lv[i13], i13
    q_b0 = FTS._forecast_q(bk_base, past_all, P.H, 128)
    l_b0 = C3.pinball(yn_all, C3.norm(q_b0, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)
    del bk_base; torch.cuda.empty_cache()

    p_pl, f_pl, _, _ = P.build_planted_examples(df, series_of, bg_pools, arm="exact", seed=0)
    rows = []
    # Health-gated LRs (<5% drift_d0) instead of 3e-4 (+19% drift!)
    for mode, lr in [("lora_r16_frozen_stem", 5e-5), ("stem_and_head_only", 5e-5)]:
        bk = FTS.load_backend("c3", "amazon/chronos-3-small", device)
        model = bk["model"]
        if mode == "lora_r16_frozen_stem":
            n_inj = inject_lora_c3(model, r=16)
            print(f"  [{mode}] injected {n_inj} LoRA attention adapters (patch stem 100% FROZEN)", flush=True)
        else:
            for name, p in model.named_parameters():
                p.requires_grad = ("input_patch_embedding" in name) or ("output_patch_embedding" in name) or ("frame" in name)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  [{mode}] trainable params = {trainable/1e6:.2f}M / {total/1e6:.1f}M ({100*trainable/total:.1f}%)", flush=True)

        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        rng = np.random.default_rng(17)
        order = rng.permutation(len(p_pl))
        bs, n_pl = 64, 32
        plant_steps = int(math.ceil(len(p_pl) / n_pl))
        total_steps = plant_steps + 50
        for step in range(total_steps):
            for pg in opt.param_groups:
                pg["lr"] = FTS.cosine_lr(step, total_steps, lr, warmup=80)
            if step < plant_steps:
                idx = order[step * n_pl: (step + 1) * n_pl]
                bp, bf = P.sample_background(bg_pools, bs - len(idx), rng)
                pb, fb = np.concatenate([p_pl[idx], bp], axis=0), np.concatenate([f_pl[idx], bf], axis=0)
            else:
                pb, fb = P.sample_background(bg_pools, bs, rng)
            loss = FTS.train_step(bk, pb, fb, None, device)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        model.eval()
        q0 = FTS._forecast_q(bk, past_all, P.H, 128)
        l0 = C3.pinball(yn_all, C3.norm(q0, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)
        drift_d0 = float((l0[~is_mem].mean() - l_b0[~is_mem].mean()) / l_b0[~is_mem].mean())
        sh_scores = {}
        for d in [1, 8, 16, 24, 32]:
            qd = FTS._forecast_q(bk, past_all[:, :-d], P.H + d, 128)[:, :, d: d + P.H]
            ld = C3.pinball(yn_all, C3.norm(qd, loc_all, sc_all)[:, idx_eval], lv_eval).mean(1)
            sh_scores[d] = np.log(np.maximum(ld, 1e-8) / np.maximum(l0, 1e-8))
        score_map = dict(
            oracle_trace=-np.log(np.maximum(l0, 1e-8) / np.maximum(l_b0, 1e-8)),
            raw_loss=-l0,
            shift_1=sh_scores[1], shift_8=sh_scores[8], shift_16=sh_scores[16],
            sawtooth_8_vs_16=sh_scores[8] - sh_scores[16],
        )
        for sname, arr in score_map.items():
            r = _metrics(arr[is_mem], arr[~is_mem])
            rows.append(dict(mode=mode, trainable_pct=100.0 * trainable / total, drift_d0=drift_d0,
                             score=sname, auc=r["auc"], tpr1=r["tpr1"]))
        print(f"  [{mode}] drift={drift_d0:+.4f} | oracle={rows[-6]['auc']:.3f} | shift_1={rows[-4]['auc']:.3f} ({100*rows[-4]['tpr1']:.1f}%) | "
              f"shift_16={rows[-2]['auc']:.3f} | sawtooth={rows[-1]['auc']:.3f} ({100*rows[-1]['tpr1']:.1f}%)", flush=True)
        del bk, model, opt; torch.cuda.empty_cache()
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "lora_and_stem_ablation.csv", index=False)
    return res


# ==============================================================================
# PART 3: ARCHITECTURAL FIX — OVERLAPPING CONV STEM FROM SCRATCH (2 SEEDS)
# ==============================================================================
class OverlappingConvStemTSFM(nn.Module):
    """Same ~19M RoPE Transformer as FromScratchPatchedTSFM, replacing non-overlapping patch=16
    projection with a 2-layer overlapping Conv1d stem (kernel=15, stride=4 -> kernel=9, stride=4;
    total stride 16, heavy receptive-field overlap across adjacent patches)."""
    def __init__(self, d_model=512, n_layers=6, n_heads=8, d_ff=2048, patch_size=16, n_q=9):
        super().__init__()
        self.patch_size = patch_size
        self.n_q = n_q
        self.stem = nn.Sequential(
            nn.Conv1d(2, 128, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.Conv1d(128, d_model, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
        )
        self.out_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([FS.RoPEBlock(d_model, n_heads, d_ff, is_causal=False) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, n_q * patch_size)

    def forward(self, ctx, n_out_patches=4):
        B, Lc = ctx.shape
        pad = (-Lc) % self.patch_size
        if pad > 0:
            ctx = torch.cat([torch.full((B, pad), float("nan"), device=ctx.device, dtype=ctx.dtype), ctx], dim=1)
        obs = torch.isfinite(ctx)
        cnt = obs.sum(dim=1, keepdim=True).clamp(min=1)
        loc = torch.where(obs, ctx, 0.0).sum(dim=1, keepdim=True) / cnt
        var = torch.where(obs, (ctx - loc) ** 2, 0.0).sum(dim=1, keepdim=True) / cnt
        sc = var.sqrt().clamp(min=1e-5)
        xn = torch.where(obs, torch.arcsinh((ctx - loc) / sc), 0.0)
        # (B, 2, L_pad) -> stem -> (B, D, L_pad/16) -> (B, n_in, D)
        in_emb = self.stem(torch.stack([xn, obs.float()], dim=1)).transpose(1, 2)
        out_emb = self.out_token.expand(B, n_out_patches, -1)
        x = torch.cat([in_emb, out_emb], dim=1)
        cos, sin = FS._rope_cache(x.size(1), self.blocks[0].head_dim, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h_out = self.ln_f(x[:, -n_out_patches:])
        q_norm = self.out_proj(h_out).view(B, n_out_patches, self.n_q, self.patch_size)
        q_norm = q_norm.permute(0, 2, 1, 3).reshape(B, self.n_q, n_out_patches * self.patch_size)
        return torch.sinh(q_norm.clamp(-8.0, 8.0)) * sc[:, None, :] + loc[:, None, :]


def run_conv_stem_fix(bg_pools, device):
    print("\n=== [Mech 3/4] Architectural Fix: Overlapping Conv Stem From Scratch (2 seeds, fixed_window) ===", flush=True)
    rows = []
    lv_t = torch.tensor(FS.QUANTILES, dtype=torch.float32, device=device)[None, :, None]
    steps, bs, lr = 10000, 128, 3e-4

    for seed in (0, 1):
        df, series_of = P.build_benchmark(group_seed=seed)
        p_pl, f_pl, _, _ = P.build_planted_examples(df, series_of, bg_pools, arm="exact", seed=seed)
        torch.manual_seed(seed + 5000); np.random.seed(seed + 5000)
        model = OverlappingConvStemTSFM().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        rng = np.random.default_rng(seed + 77)
        plant_end = int(steps * 0.90)
        pl_order = rng.permutation(len(p_pl))

        model.train()
        for step in range(steps):
            for pg in opt.param_groups:
                pg["lr"] = FS.cosine_lr(step, steps, lr, warmup=500)
            if step < plant_end:
                c0 = int(round(step * len(pl_order) / plant_end))
                c1 = int(round((step + 1) * len(pl_order) / plant_end))
                idx = pl_order[c0:c1]
                if len(idx) > 0:
                    bp, bf = P.sample_background(bg_pools, bs - len(idx), rng)
                    pb, fb = np.concatenate([p_pl[idx], bp], axis=0), np.concatenate([f_pl[idx], bf], axis=0)
                else:
                    pb, fb = P.sample_background(bg_pools, bs, rng)
            else:
                pb, fb = P.sample_background(bg_pools, bs, rng)
            x = torch.tensor(pb, dtype=torch.float32, device=device)
            y = torch.tensor(fb, dtype=torch.float32, device=device)
            obs = torch.isfinite(x); cnt = obs.sum(dim=1, keepdim=True).clamp(min=1)
            loc = torch.where(obs, x, 0.0).sum(dim=1, keepdim=True) / cnt
            sc = (torch.where(obs, (x - loc) ** 2, 0.0).sum(dim=1, keepdim=True) / cnt).sqrt().clamp(min=1e-5)
            q_raw = model(x, n_out_patches=4)
            qn = torch.arcsinh((q_raw - loc[:, None, :]) / sc[:, None, :])
            yn = torch.arcsinh((torch.nan_to_num(y, nan=0.0) - loc) / sc)
            m_y = torch.isfinite(y).float()
            diff = yn[:, None, :] - qn
            loss = (2.0 * torch.abs(diff * ((diff <= 0).to(qn.dtype) - lv_t)) * m_y[:, None, :]).sum() / (m_y.sum().clamp(min=1.0) * len(FS.QUANTILES))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        ev = df[df.dose != -1].reset_index(drop=True)
        past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in ev.itertuples(index=False)]).astype(np.float32)
        fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in ev.itertuples(index=False)]).astype(np.float32)
        pin0, mae0 = FS.eval_patched(model, past_all, fut_all, 0, device)
        d64, d0, dlo = (ev.dose == 64).to_numpy(), (ev.dose == 0).to_numpy(), (ev.dose == -2).to_numpy()
        sh_map = {"raw_loss": -pin0}
        for d in [1, 4, 8, 16, 24, 32]:
            pd_v, _ = FS.eval_patched(model, past_all, fut_all, d, device)
            sh_map[f"shift_{d}"] = np.log(np.maximum(pd_v, 1e-8) / np.maximum(pin0, 1e-8))
        sh_map["sawtooth_8_vs_16"] = sh_map["shift_8"] - sh_map["shift_16"]
        for sname, arr in sh_map.items():
            r = _metrics(arr[d64], arr[d0])
            rows.append(dict(arch="conv_stem_overlap", seed=seed, score=sname, auc=r["auc"], tpr1=r["tpr1"],
                             leftout_loss=float(pin0[dlo].mean()), leftout_mae=float(mae0[dlo].mean())))
        print(f"  [conv_stem s{seed}] leftout_mae={mae0[dlo].mean():.4f} | raw={rows[-8]['auc']:.3f} | "
              f"shift_4={rows[-6]['auc']:.3f} ({100*rows[-6]['tpr1']:.1f}%) | shift_16={rows[-4]['auc']:.3f} | "
              f"sawtooth={rows[-1]['auc']:.3f}", flush=True)
        del model, opt; torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "conv_stem_fix.csv", index=False)
    return res


# ==============================================================================
# PART 4: UNLEARNING BYPASS (@ SHIFT +16) & INFERENCE-TIME RANDOM-SHIFT SHIELD
# ==============================================================================
def run_unlearning_and_shield(df, series_of, bg_pools, device):
    print("\n=== [Mech 4/4] Shift-0 Unlearning Bypass & Inference-Time Shift Shield (Chronos-3) ===", flush=True)
    ckpt = Path("outputs/gated_ladder_c3/exact_s0/checkpoint")
    if not (ckpt / "config.json").exists():
        ckpt = Path("outputs/ladder_c3/exact_s0/checkpoint")
    sub = _balanced_sub(df, n_each=150)
    is_mem = (sub.dose == 64).to_numpy()
    past_all = np.stack([series_of[r.dataset][r.series][r.start - P.L: r.start] for r in sub.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + P.H] for r in sub.itertuples(index=False)]).astype(np.float64)
    loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, sc_all)

    bk_base = FTS.load_backend("c3", "amazon/chronos-3-small", device)
    bk = FTS.load_backend("c3", str(ckpt), device)
    lv = bk["levels"]; i13 = C3.subset(lv, C3.LV13); lv_eval, idx_eval = lv[i13], i13
    i_med = int(np.argmin(np.abs(lv - 0.5)))

    def eval_all(bk_cur, d=0):
        inp = past_all if d == 0 else past_all[:, :-d]
        q = FTS._forecast_q(bk_cur, inp, P.H + d, 128)[:, :, d: d + P.H]
        qn = C3.norm(q, loc_all, sc_all)
        pin = C3.pinball(yn_all, qn[:, idx_eval], lv_eval).mean(1)
        mae = np.abs(yn_all - qn[:, i_med, :]).mean(1)
        return pin, mae

    b_pin0, _ = eval_all(bk_base, 0)
    b_pin16, _ = eval_all(bk_base, 16)

    # A. Inference-Time Random-Shift Shield Pareto (zero retraining! Just drop u random steps at inference!)
    shield_rows = []
    p0_pin, p0_mae = eval_all(bk, 0)
    # Non-member baseline MAE = clean forecasting utility
    base_non_mae = float(p0_mae[~is_mem].mean())
    base_non_pin = float(p0_pin[~is_mem].mean())
    for k_drop in [0, 1, 2, 4, 8, 12, 16]:
        pk_pin, pk_mae = (p0_pin, p0_mae) if k_drop == 0 else eval_all(bk, k_drop)
        b_pk = b_pin0 if k_drop == 0 else eval_all(bk_base, k_drop)[0]
        r_ora = _metrics((-np.log(np.maximum(pk_pin, 1e-8) / np.maximum(b_pk, 1e-8)))[is_mem],
                         (-np.log(np.maximum(pk_pin, 1e-8) / np.maximum(b_pk, 1e-8)))[~is_mem])
        r_raw = _metrics((-pk_pin)[is_mem], (-pk_pin)[~is_mem])
        shield_rows.append(dict(
            shield_drop=k_drop,
            non_mae=float(pk_mae[~is_mem].mean()),
            non_mae_cost_pct=100.0 * (float(pk_mae[~is_mem].mean()) / base_non_mae - 1.0),
            non_pin_cost_pct=100.0 * (float(pk_pin[~is_mem].mean()) / base_non_pin - 1.0),
            oracle_auc=r_ora["auc"], oracle_tpr1=r_ora["tpr1"],
            raw_auc=r_raw["auc"], raw_tpr1=r_raw["tpr1"],
        ))
    pd.DataFrame(shield_rows).to_csv(OUT_DIR / "inference_shift_shield.csv", index=False)
    print("  Inference-Time Shift Shield (Chronos-3):\n" + pd.DataFrame(shield_rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    # B. Targeted Shift-0 Unlearning Bypass (Gradient Ascent + Retain Loss on Shift-0 target windows!)
    # Unlearn the 150 member windows at Shift 0 (standard GA + retain background), then evaluate BOTH Shift 0 AND Shift +16!
    mem_p = past_all[is_mem]
    mem_f = fut_all[is_mem].astype(np.float32)
    model = bk["model"]; model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    rng = np.random.default_rng(7)
    unlearn_rows = []
    for step in range(41):
        if step in (0, 5, 10, 20, 40):
            model.eval()
            p_s0, _ = eval_all(bk, 0)
            p_s16, _ = eval_all(bk, 16)
            ora0 = _metrics((-np.log(np.maximum(p_s0, 1e-8) / np.maximum(b_pin0, 1e-8)))[is_mem],
                            (-np.log(np.maximum(p_s0, 1e-8) / np.maximum(b_pin0, 1e-8)))[~is_mem])
            ora16 = _metrics((-np.log(np.maximum(p_s16, 1e-8) / np.maximum(b_pin16, 1e-8)))[is_mem],
                             (-np.log(np.maximum(p_s16, 1e-8) / np.maximum(b_pin16, 1e-8)))[~is_mem])
            unlearn_rows.append(dict(
                unlearn_step=step,
                non_pin0=float(p_s0[~is_mem].mean()),
                mem_pin0=float(p_s0[is_mem].mean()),
                mem_pin16=float(p_s16[is_mem].mean()),
                shift0_oracle_auc=ora0["auc"], shift0_oracle_tpr1=ora0["tpr1"],
                shift16_oracle_auc=ora16["auc"], shift16_oracle_tpr1=ora16["tpr1"],
            ))
            model.train()
        if step == 40:
            break
        # Gradient ascent on Shift-0 forget set (clamped) + retain on background
        fi = rng.integers(len(mem_p), size=32)
        bp, bf = P.sample_background(bg_pools, 64, rng)
        loss_forget = FTS.train_step(bk, mem_p[fi], mem_f[fi], None, device)
        loss_retain = FTS.train_step(bk, bp, bf, None, device)
        # GradDiff unlearning loss: retain - 0.15 * min(forget, 3.0)
        loss = loss_retain - 0.15 * torch.clamp(loss_forget, max=3.0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

    pd.DataFrame(unlearn_rows).to_csv(OUT_DIR / "unlearning_shift16_bypass.csv", index=False)
    print("  Targeted Shift-0 Unlearning vs Shift-16 Re-Aligned Memory:\n" + pd.DataFrame(unlearn_rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    del bk, bk_base, model, opt; torch.cuda.empty_cache()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_mech_and_security.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        df, series_of = P.build_benchmark(group_seed=0)
        bg_pools = P.load_background_pools()

        run_layer_comb(df, series_of, device)
        run_lora_ablation(df, series_of, bg_pools, device)
        if os.environ.get("ONLY_LAYER_LORA") != "1":
            run_conv_stem_fix(bg_pools, device)
            run_unlearning_and_shield(df, series_of, bg_pools, device)

        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nMechanistic & Security suite finished in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
