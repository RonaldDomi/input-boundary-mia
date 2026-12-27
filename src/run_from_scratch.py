"""Wave C — From-Scratch Pretraining of Compact (~18M) Binned vs. Patched TSFMs.

Trains two clean, matched-capacity (~18M param) 6-layer RoPE Transformers STRICTLY FROM RANDOM INITIALIZATION
on the 8 background corpora + coin-flip planted 2026 series (doses 0, 1, 4, 16, 64) under 3 pretraining recipes:
  1. fixed_window : fixed origin planted windows (exact framing every epoch)
  2. random_crop  : uniform random crops d ~ Unif[-63..+63] (equal expected value exposure)
  3. full_recipe  : random crop + scale jitter (Binned) or TSMixup (Patched)

Evaluates:
  - Held-out forecasting utility (NLL / pinball + MAE on completely left-out 2026 datasets)
  - Framing-shift probes (scale +-0.5%, +-2% on Binned; shift 1, 8, 16, 24, 32 + sawtooth on Patched)
  - Raw loss & reference-free TPR@1%FPR across doses {1, 4, 16, 64} vs dose 0!

    ARCH=binned  OUT=outputs/from_scratch/binned  uv run python src/run_from_scratch.py
    ARCH=patched OUT=outputs/from_scratch/patched uv run python src/run_from_scratch.py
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
from eval_utils import auc
from run_record import RunRecord

L, H = P.L, P.H  # 512, 64
PATCH = 16
N_BINS = 1024
BIN_MIN, BIN_MAX = -10.0, 10.0
QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float32)


# ==============================================================================
# COMPACT ~18M PARAM RoPE TRANSFORMER BUILDING BLOCKS
# ==============================================================================
def _rope_cache(seq_len, head_dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def _apply_rope(x, cos, sin):
    # x: (B, H, T, D)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class RoPEBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, is_causal=False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_causal = is_causal
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = _apply_rope(q, cos[:, :, :T], sin[:, :, :T])
        k = _apply_rope(k, cos[:, :, :T], sin[:, :, :T])
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.ff(self.ln2(x))
        return x


class FromScratchBinnedTSFM(nn.Module):
    """~19M param causal decoder-only binned TSFM (mean-abs per-window scaling + 1024 uniform bins)."""
    def __init__(self, d_model=512, n_layers=6, n_heads=8, d_ff=2048, vocab=N_BINS + 2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([RoPEBlock(d_model, n_heads, d_ff, is_causal=True) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.head.weight = self.emb.weight  # weight tying

    def forward(self, tok_ids):
        x = self.emb(tok_ids)
        cos, sin = _rope_cache(tok_ids.size(1), self.blocks[0].head_dim, tok_ids.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.head(self.ln_f(x))


class FromScratchPatchedTSFM(nn.Module):
    """~19M param RoPE patched TSFM (InstanceNorm + patch=16 input/output patches + 9-quantile pinball head).
    Exact Chronos-3-style bidirectional patch encoder with shared output-patch tokens."""
    def __init__(self, d_model=512, n_layers=6, n_heads=8, d_ff=2048, patch_size=PATCH, n_q=9):
        super().__init__()
        self.patch_size = patch_size
        self.n_q = n_q
        self.in_proj = nn.Linear(patch_size * 2, d_model)  # [values, observed_mask]
        self.out_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([RoPEBlock(d_model, n_heads, d_ff, is_causal=False) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, n_q * patch_size)

    def forward(self, ctx, n_out_patches=4):
        # ctx: (B, L_ctx), may contain NaN; left-pad to multiple of patch_size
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
        n_in = xn.size(1) // self.patch_size
        vp = xn.view(B, n_in, self.patch_size)
        mp = obs.float().view(B, n_in, self.patch_size)
        in_emb = self.in_proj(torch.cat([vp, mp], dim=-1))
        out_emb = self.out_token.expand(B, n_out_patches, -1)
        x = torch.cat([in_emb, out_emb], dim=1)
        cos, sin = _rope_cache(x.size(1), self.blocks[0].head_dim, x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h_out = self.ln_f(x[:, -n_out_patches:])  # (B, n_out, D)
        q_norm = self.out_proj(h_out).view(B, n_out_patches, self.n_q, self.patch_size)
        q_norm = q_norm.permute(0, 2, 1, 3).reshape(B, self.n_q, n_out_patches * self.patch_size)
        # Map back to raw units via sinh * sc + loc
        return torch.sinh(q_norm.clamp(-8.0, 8.0)) * sc[:, None, :] + loc[:, None, :]


# ==============================================================================
# BINNED TOKENIZATION HELPERS
# ==============================================================================
def _mean_abs_scale(past_np):
    obs = np.isfinite(past_np)
    s = np.where(obs, np.abs(past_np), 0.0).sum(axis=1) / np.maximum(obs.sum(axis=1), 1)
    return np.where(s < 1e-5, 1.0, s).astype(np.float32)


def _bin_encode(arr_np, scale_np):
    """Map values / scale into [2 .. N_BINS+1]; NaN -> 0 (PAD/MASK)."""
    obs = np.isfinite(arr_np)
    scaled = np.where(obs, arr_np / scale_np[:, None], 0.0)
    scaled = np.clip(scaled, BIN_MIN, BIN_MAX)
    idx = np.floor((scaled - BIN_MIN) / (BIN_MAX - BIN_MIN) * (N_BINS - 1)).astype(np.int64) + 2
    idx = np.clip(idx, 2, N_BINS + 1)
    idx[~obs] = 0
    return idx


def _bin_centers():
    return np.linspace(BIN_MIN, BIN_MAX, N_BINS, dtype=np.float32)


# ==============================================================================
# TRAINING & EVALUATION LOOPS
# ==============================================================================
def cosine_lr(step, total_steps, base_lr, warmup=500, min_lr=1e-5):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def build_planted_for_recipe(df, series_of, bg_pools, arch, recipe, seed):
    if recipe == "fixed_window":
        return P.build_planted_examples(df, series_of, bg_pools, arm="exact", seed=seed)
    if recipe == "random_crop":
        return P.build_planted_examples(df, series_of, bg_pools, arm="crop", seed=seed)
    if recipe == "full_recipe":
        # Random crop + scale jitter (Binned) or TSMixup (Patched)
        if arch == "binned":
            p, f, _, ku = P.build_planted_examples(df, series_of, bg_pools, arm="crop", seed=seed)
            rng = np.random.default_rng(seed + 555)
            m = rng.uniform(0.98, 1.02, size=len(p)).astype(np.float32)
            return p, f, m, ku
        else:
            p1, f1, m1, ku = P.build_planted_examples(df, series_of, bg_pools, arm="crop", seed=seed)
            rng = np.random.default_rng(seed + 555)
            bp, bf = P.sample_background(bg_pools, len(p1), rng)
            ws = rng.dirichlet([1.5, 1.5], size=len(p1)).astype(np.float32)
            # Blend 50% of cropped examples with background (TSMixup + random crop)
            seq = np.concatenate([p1, f1], axis=1)
            bseq = np.concatenate([bp, bf], axis=1)
            sn = seq / np.maximum(np.nanmean(np.abs(seq), axis=1, keepdims=True), 1e-5)
            bn = bseq / np.maximum(np.nanmean(np.abs(bseq), axis=1, keepdims=True), 1e-5)
            mix = ws[:, 0:1] * sn + ws[:, 1:2] * bn
            return mix[:, :L].astype(np.float32), mix[:, L:].astype(np.float32), m1, ku
    raise ValueError(recipe)


@torch.no_grad()
def eval_binned(model, past_np, fut_np, scale_mult=1.0, device="cuda", bs=256):
    model.eval()
    sc = _mean_abs_scale(past_np) * scale_mult
    p_tok = _bin_encode(past_np, sc)
    f_tok = _bin_encode(fut_np, sc)
    seq = np.concatenate([p_tok, f_tok], axis=1)  # (N, 576)
    nlls, maes = [], []
    centers = torch.tensor(_bin_centers(), device=device)
    for s in range(0, len(seq), bs):
        b = torch.tensor(seq[s: s + bs], dtype=torch.long, device=device)
        logits = model(b[:, :-1]).float()  # predict pos 1..575
        # Target future sits at indices L..L+H-1 -> predicted from L-1..L+H-2; skip first target step -> L..L+H-2
        fut_logits = logits[:, L: L + H - 1]
        fut_tgt = b[:, L + 1: L + H]
        logp = torch.log_softmax(fut_logits, dim=-1)
        tlp = logp.gather(-1, fut_tgt.unsqueeze(-1)).squeeze(-1)
        nlls.append((-tlp.mean(dim=1)).cpu().numpy())
        probs = logp[..., 2: 2 + N_BINS].exp()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        exp_v = (probs * centers[None, None, :]).sum(dim=-1)
        true_v = centers[(fut_tgt - 2).clamp(0, N_BINS - 1)]
        maes.append((exp_v - true_v).abs().mean(dim=1).cpu().numpy())
    return np.concatenate(nlls), np.concatenate(maes)


@torch.no_grad()
def eval_patched(model, past_np, fut_np, shift_d=0, device="cuda", bs=256):
    model.eval()
    loc, sc = C3.loc_scale(past_np.astype(np.float64))
    yn = C3.norm(fut_np.astype(np.float64), loc, sc)
    inp = past_np if shift_d == 0 else past_np[:, :-shift_d]
    n_out = int(math.ceil((H + shift_d) / PATCH))
    qs = []
    for s in range(0, len(inp), bs):
        x = torch.tensor(inp[s: s + bs], dtype=torch.float32, device=device)
        q = model(x, n_out_patches=n_out)[:, :, shift_d: shift_d + H]
        qs.append(q.float().cpu().numpy())
    q_all = np.concatenate(qs, axis=0).astype(np.float64)
    qn = C3.norm(q_all, loc, sc)
    pin = C3.pinball(yn, qn, QUANTILES).mean(1)
    mae = np.abs(yn - qn[:, 4, :]).mean(1)
    return pin, mae


def train_and_eval_one(arch, recipe, seed, steps, bs, lr, df, series_of, bg_pools, out_dir, device):
    tag = f"{arch}_{recipe}_s{seed}"
    sum_path = out_dir / f"{tag}_summary.csv"
    if sum_path.exists():
        print(f"  [{tag}] exists; loading", flush=True)
        return pd.read_csv(sum_path)

    torch.manual_seed(seed + 1000)
    np.random.seed(seed + 1000)
    model = (FromScratchBinnedTSFM() if arch == "binned" else FromScratchPatchedTSFM()).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== From-Scratch [{tag}] ({n_params:.1f}M params, {steps} steps, bs={bs}, lr={lr:.1e}) ===", flush=True)

    p_pl, f_pl, m_pl, _ = build_planted_for_recipe(df, series_of, bg_pools, arch, recipe, seed)
    rng = np.random.default_rng(seed + 77)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    lv_t = torch.tensor(QUANTILES, dtype=torch.float32, device=device)[None, :, None]

    # Spread 100% of planted examples uniformly across the first 90% of pretraining, last 10% pure background cooldown!
    plant_end = int(steps * 0.90)
    pl_order = rng.permutation(len(p_pl))
    t0, losses = time.time(), []

    model.train()
    for step in range(steps):
        cur_lr = cosine_lr(step, steps, lr, warmup=min(500, steps // 10))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if step < plant_end:
            c0 = int(round(step * len(pl_order) / plant_end))
            c1 = int(round((step + 1) * len(pl_order) / plant_end))
            idx = pl_order[c0:c1]
            if len(idx) > 0:
                bp, bf = P.sample_background(bg_pools, bs - len(idx), rng)
                pb = np.concatenate([p_pl[idx], bp], axis=0)
                fb = np.concatenate([f_pl[idx], bf], axis=0)
                mb = np.concatenate([m_pl[idx], np.ones(len(bp), dtype=np.float32)], axis=0)
            else:
                pb, fb = P.sample_background(bg_pools, bs, rng)
                mb = np.ones(bs, dtype=np.float32)
        else:
            pb, fb = P.sample_background(bg_pools, bs, rng)
            mb = np.ones(bs, dtype=np.float32)

        if arch == "binned":
            sc = _mean_abs_scale(pb) * mb
            pt = _bin_encode(pb, sc)
            ft = _bin_encode(fb, sc)
            seq = torch.tensor(np.concatenate([pt, ft], axis=1), dtype=torch.long, device=device)
            logits = model(seq[:, :-1])
            # Supervise future tokens L..L+H-1 (predicted from L-1..L+H-2)
            tgt = seq[:, L:].clone()
            tgt[tgt == 0] = -100
            loss = F.cross_entropy(logits[:, L - 1:].reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        else:
            x = torch.tensor(pb, dtype=torch.float32, device=device)
            y = torch.tensor(fb, dtype=torch.float32, device=device)
            obs = torch.isfinite(x)
            cnt = obs.sum(dim=1, keepdim=True).clamp(min=1)
            loc = torch.where(obs, x, 0.0).sum(dim=1, keepdim=True) / cnt
            sc = (torch.where(obs, (x - loc) ** 2, 0.0).sum(dim=1, keepdim=True) / cnt).sqrt().clamp(min=1e-5)
            q_raw = model(x, n_out_patches=H // PATCH)
            qn = torch.arcsinh((q_raw - loc[:, None, :]) / sc[:, None, :])
            yn = torch.arcsinh((torch.nan_to_num(y, nan=0.0) - loc) / sc)
            m_y = torch.isfinite(y).float()
            diff = yn[:, None, :] - qn
            loss = (2.0 * torch.abs(diff * ((diff <= 0).to(qn.dtype) - lv_t)) * m_y[:, None, :]).sum() / (m_y.sum().clamp(min=1.0) * len(QUANTILES))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 1000 == 0 or step == steps - 1:
            print(f"    [{tag}] step {step + 1:5d}/{steps} lr={cur_lr:.2e} loss={np.mean(losses[-200:]):.4f} "
                  f"({(time.time() - t0) / 60:.1f}m)", flush=True)

    # Evaluate on ALL eval series (doses 0,1,4,16,64 + leftout -2)
    ev = df[df.dose != -1].reset_index(drop=True)
    past_all = np.stack([series_of[r.dataset][r.series][r.start - L: r.start] for r in ev.itertuples(index=False)]).astype(np.float32)
    fut_all = np.stack([series_of[r.dataset][r.series][r.start: r.start + H] for r in ev.itertuples(index=False)]).astype(np.float32)

    scores = {}
    if arch == "binned":
        nll0, mae0 = eval_binned(model, past_all, fut_all, 1.0, device)
        nll_lo05, _ = eval_binned(model, past_all, fut_all, 0.995, device)
        nll_hi05, _ = eval_binned(model, past_all, fut_all, 1.005, device)
        nll_lo2, _ = eval_binned(model, past_all, fut_all, 0.98, device)
        nll_hi2, _ = eval_binned(model, past_all, fut_all, 1.02, device)
        scores["raw_loss"] = -nll0
        scores["scale_drop_0.5%"] = 0.5 * (nll_lo05 + nll_hi05) - nll0
        scores["scale_drop_2%"] = 0.5 * (nll_lo2 + nll_hi2) - nll0
        lo_mask = (ev.dose == -2).to_numpy()
        leftout_loss = float(nll0[lo_mask].mean())
        leftout_mae = float(mae0[lo_mask].mean())
    else:
        pin0, mae0 = eval_patched(model, past_all, fut_all, 0, device)
        scores["raw_loss"] = -pin0
        for d in [1, 4, 8, 16, 24, 32, 48, 64]:
            pin_d, _ = eval_patched(model, past_all, fut_all, d, device)
            scores[f"shift_{d}"] = np.log(np.maximum(pin_d, 1e-8) / np.maximum(pin0, 1e-8))
        scores["sawtooth_8_vs_16"] = scores["shift_8"] - scores["shift_16"]
        scores["sawtooth_24_vs_32"] = scores["shift_24"] - scores["shift_32"]
        lo_mask = (ev.dose == -2).to_numpy()
        leftout_loss = float(pin0[lo_mask].mean())
        leftout_mae = float(mae0[lo_mask].mean())

    M_df = ev[["dataset", "series", "unit", "dose"]].copy()
    for k, v in scores.items():
        M_df[k] = v
    M_df.to_parquet(out_dir / f"{tag}_scores.parquet", index=False)

    ev_only = M_df[M_df.dose >= 0]
    rows = []
    for sname in scores:
        for dose_k in [1, 4, 16, 64]:
            per = [auc(g[g.dose == dose_k][sname], g[g.dose == 0][sname])
                   for _, g in ev_only.groupby("dataset")
                   if (g.dose == dose_k).sum() >= 2 and (g.dose == 0).sum() >= 5]
            m_all = ev_only[ev_only.dose == dose_k][sname].to_numpy()
            n_all = ev_only[ev_only.dose == 0][sname].to_numpy()
            thr = float(np.quantile(n_all, 0.99))
            rows.append(dict(arch=arch, recipe=recipe, seed=seed, score=sname, dose=dose_k,
                             auc_mean=float(np.mean(per)), auc_pooled=float(auc(m_all, n_all)),
                             tpr1=float((m_all > thr).mean()),
                             leftout_loss=leftout_loss, leftout_mae=leftout_mae))
    summ = pd.DataFrame(rows)
    summ.to_csv(sum_path, index=False)
    print(f"  [{tag}] leftout_loss={leftout_loss:.4f}, leftout_mae={leftout_mae:.4f}", flush=True)
    piv = summ.pivot(index="score", columns="dose", values="auc_mean")
    piv["d64_tpr1"] = summ[summ.dose == 64].set_index("score")["tpr1"]
    print(piv.round(3).to_string(), flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return summ


def main():
    arch = os.environ.get("ARCH", "patched")
    out_dir = Path(os.environ.get("OUT", f"outputs/from_scratch/{arch}"))
    steps = int(os.environ.get("STEPS", "10000"))
    bs = int(os.environ.get("BATCH_SIZE", "128"))
    lr = float(os.environ.get("LR", "3e-4"))
    seeds = [int(x) for x in os.environ.get("SEEDS", "0,1").split(",")]
    recipes = os.environ.get("RECIPES", "fixed_window,random_crop,full_recipe").split(",")

    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(arch=arch, steps=steps, bs=bs, lr=lr, seeds=seeds, recipes=recipes, out=str(out_dir))

    with RunRecord(out_dir, cfg) as record:
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        bg_pools = P.load_background_pools()
        all_s = []
        for seed in seeds:
            df, series_of = P.build_benchmark(group_seed=seed)
            for recipe in recipes:
                all_s.append(train_and_eval_one(arch, recipe, seed, steps, bs, lr, df, series_of, bg_pools, out_dir, device))
        full = pd.concat(all_s, ignore_index=True)
        full.to_csv(out_dir / "all_summaries.csv", index=False)
        agg = full.groupby(["arch", "recipe", "score", "dose"]).agg(
            auc_mean=("auc_mean", "mean"), auc_sd=("auc_mean", "std"),
            tpr1_mean=("tpr1", "mean"), leftout_loss=("leftout_loss", "mean"),
            leftout_mae=("leftout_mae", "mean")).reset_index()
        agg.to_csv(out_dir / "report_agg.csv", index=False)
        lines = [f"From-Scratch Pretraining Report: {arch} ({steps} steps, seeds={seeds})\n"]
        for rec, g in agg.groupby("recipe"):
            lines.append(f"== recipe: {rec} (leftout_loss={g.leftout_loss.iloc[0]:.4f}, leftout_mae={g.leftout_mae.iloc[0]:.4f})")
            piv = g.pivot(index="score", columns="dose", values="auc_mean")
            piv["d64_tpr1"] = g[g.dose == 64].set_index("score")["tpr1_mean"]
            lines.append(piv.round(3).to_string())
            lines.append("")
        (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)
    print("done")


if __name__ == "__main__":
    main()
