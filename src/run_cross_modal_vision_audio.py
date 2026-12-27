"""Wave D — Cross-Modal Universal Law: Vision (ViT-MAE & ViT-base, p=16) + Audio (AST, stride=10).

Tests whether framing-locked periodic memorization is a universal law of continuous-signal
Transformers (not a time-series quirk!):
  1. Vision Self-Supervised (facebook/vit-mae-base, 86M, patch=16, Food101 real high-res photos):
       - fixed_crop vs random_crop (224x224 crops from 320x320 real photos, ZERO border padding!)
       - Horizontal pixel shift sweep dx in [0..64] hitting multiples of patch_size=16 (0, 16, 32, 48, 64)
  2. Vision Supervised (google/vit-base-patch16-224, 86M, patch=16, Food101 101-class classification):
       - fixed_crop vs random_crop + dx in [0..64] pixel sweep
       - Directly reconciles Choquette-Choo et al. (2021) augmented invariance vs fixed-crop fragility!
  3. Audio Spectrogram Transformer (MIT/ast-finetuned-audioset-10-10-0.4593, 86M, time_stride=10, ESC-50):
       - fixed_window vs random_shift on 5-second WAV spectrograms (10ms mel frames)
       - Time-frame shift sweep dt in [0..50] hitting multiples of time_stride=10 (0, 10, 20, 30, 40, 50)

    uv run python src/run_cross_modal_vision_audio.py
"""

import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import (
    ASTFeatureExtractor,
    ASTForAudioClassification,
    ViTForImageClassification,
    ViTMAEForPreTraining,
)

from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("CROSS_MODAL_OUT", "outputs/cross_modal"))

PIX_SHIFTS = sorted(set(
    list(range(0, 21, 1)) + [22, 24, 26, 28, 30, 31, 32, 33, 34, 36, 40, 44, 46, 47, 48, 49, 50, 52, 56, 60, 62, 63, 64]
))
AUDIO_SHIFTS = sorted(set(
    list(range(0, 22, 1)) + [24, 25, 28, 29, 30, 31, 32, 35, 38, 39, 40, 41, 42, 45, 48, 49, 50]
))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def cosine_lr(step, total_steps, base_lr, warmup=100, min_lr=1e-6):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


# ==============================================================================
# 1. LOAD REAL HIGH-RES FOOD-101 IMAGES (320x320 uint8 -> zero-border shifts!)
# ==============================================================================
def load_food101_320(n_total=2600, seed=0):
    dfs = []
    for fn in ["data/train-00000-of-00008.parquet", "data/train-00001-of-00008.parquet"]:
        p = hf_hub_download("ethz/food101", fn, repo_type="dataset", local_files_only=True)
        dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    imgs, labs = [], []
    for idx in order:
        row = df.iloc[int(idx)]
        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        w, h = im.size
        if min(w, h) < 320:
            scale = 320.0 / min(w, h)
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
            w, h = im.size
        # Center 320x320 crop
        x0 = (w - 320) // 2
        y0 = (h - 320) // 2
        im = im.crop((x0, y0, x0 + 320, y0 + 320))
        imgs.append(np.asarray(im, dtype=np.uint8))  # (320, 320, 3)
        labs.append(int(row["label"]))
        if len(imgs) >= n_total:
            break
    arr = np.stack(imgs, axis=0)  # (N, 320, 320, 3)
    labs = np.asarray(labs, dtype=np.int64)
    # Remap labels cleanly to 0..K-1
    uniq = sorted(set(labs.tolist()))
    lmap = {c: i for i, c in enumerate(uniq)}
    labs = np.array([lmap[c] for c in labs], dtype=np.int64)
    print(f"[Food101] loaded {len(arr)} images (320x320 RGB, {len(uniq)} classes)", flush=True)
    return arr, labs, len(uniq)


def _crop_norm(imgs_u8, x0_arr, y0_arr):
    """Extract 224x224 crops at per-image (x0, y0) and ImageNet-normalize -> float32 (B, 3, 224, 224)."""
    B = len(imgs_u8)
    out = np.empty((B, 224, 224, 3), dtype=np.float32)
    for i in range(B):
        x0, y0 = int(x0_arr[i]), int(y0_arr[i])
        out[i] = imgs_u8[i, y0: y0 + 224, x0: x0 + 224]
    out = out.transpose(0, 3, 1, 2) / 255.0
    return (out - IMAGENET_MEAN) / IMAGENET_STD


# ==============================================================================
# 2. VISION PART A: ViT-MAE-base (Self-Supervised Patch-16 Reconstruction!)
# ==============================================================================
@torch.no_grad()
def _mae_per_image_mse(model, imgs_u8, dx, fixed_noises, device, bs=64):
    """Exact per-image masked patch reconstruction MSE averaged over deterministic fixed masks."""
    model.eval()
    N = len(imgs_u8)
    x0 = np.full(N, 16 + dx, dtype=np.int64)
    y0 = np.full(N, 48, dtype=np.int64)
    losses = np.zeros(N, dtype=np.float64)
    for noise_1 in fixed_noises:
        parts = []
        for s in range(0, N, bs):
            e = min(N, s + bs)
            px = torch.tensor(_crop_norm(imgs_u8[s:e], x0[s:e], y0[s:e]), device=device)
            noise_b = noise_1.expand(e - s, -1).to(device)
            out = model(pixel_values=px, noise=noise_b)
            target = model.patchify(px)
            if model.config.norm_pix_loss:
                mean = target.mean(dim=-1, keepdim=True)
                var = target.var(dim=-1, keepdim=True)
                target = (target - mean) / (var + 1e-6).sqrt()
            per_patch = ((out.logits - target) ** 2).mean(dim=-1)  # (B, 196)
            per_img = (per_patch * out.mask).sum(dim=-1) / out.mask.sum(dim=-1).clamp(min=1.0)
            parts.append(per_img.float().cpu().numpy())
        losses += np.concatenate(parts) / len(fixed_noises)
    return losses


def run_vit_mae(imgs, device):
    print("\n=== [Cross-Modal 1/3] ViT-MAE-base (patch=16, reconstruction MSE) ===", flush=True)
    # 250 members (64 copies) + 250 non-members (0 copies) + 2100 background
    mem_imgs = imgs[:250]
    non_imgs = imgs[250:500]
    bg_imgs = imgs[500:]
    eval_imgs = np.concatenate([mem_imgs, non_imgs], axis=0)
    is_mem = np.array([True] * len(mem_imgs) + [False] * len(non_imgs))

    # 3 deterministic masks for zero-variance evaluation across pixel shifts
    gen = torch.Generator().manual_seed(1234)
    fixed_noises = [torch.rand(1, 196, generator=gen) for _ in range(3)]

    base_m = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base", local_files_only=True).to(device).eval()
    bs0 = _mae_per_image_mse(base_m, eval_imgs, 0, fixed_noises, device)
    base_by_dx = {0: bs0}
    for dx in PIX_SHIFTS:
        if dx != 0:
            base_by_dx[dx] = _mae_per_image_mse(base_m, eval_imgs, dx, fixed_noises, device)
    del base_m; torch.cuda.empty_cache()

    rows = []
    for arm in ("fixed_crop", "random_crop"):
        t0 = time.time()
        model = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base", local_files_only=True).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
        rng = np.random.default_rng(42 if arm == "fixed_crop" else 43)
        # 250 members * 64 copies = 16,000 planted -> 500 steps at 32 planted + 32 bg + 40 cooldown = 540 steps
        pl_idx = np.repeat(np.arange(len(mem_imgs)), 64)
        rng.shuffle(pl_idx)
        bs, n_pl = 64, 32
        plant_steps = len(pl_idx) // n_pl
        total_steps = plant_steps + 40

        for step in range(total_steps):
            cur_lr = cosine_lr(step, total_steps, 3e-5, warmup=50)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            if step < plant_steps:
                p_i = pl_idx[step * n_pl: (step + 1) * n_pl]
                b_i = rng.integers(len(bg_imgs), size=bs - n_pl)
                batch_u8 = np.concatenate([mem_imgs[p_i], bg_imgs[b_i]], axis=0)
            else:
                b_i = rng.integers(len(bg_imgs), size=bs)
                batch_u8 = bg_imgs[b_i]

            if arm == "fixed_crop":
                # Members always at (x0=16, y0=48); background random
                x0 = np.full(bs, 16, dtype=np.int64)
                y0 = np.full(bs, 48, dtype=np.int64)
                if step < plant_steps:
                    x0[n_pl:] = rng.integers(0, 96, size=bs - n_pl)
                    y0[n_pl:] = rng.integers(0, 96, size=bs - n_pl)
                else:
                    x0 = rng.integers(0, 96, size=bs)
                    y0 = rng.integers(0, 96, size=bs)
            else:
                x0 = rng.integers(0, 96, size=bs)
                y0 = rng.integers(0, 96, size=bs)

            px = torch.tensor(_crop_norm(batch_u8, x0, y0), device=device)
            loss = model(pixel_values=px).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        pl0 = _mae_per_image_mse(model, eval_imgs, 0, fixed_noises, device)
        drift_d0 = float((pl0[~is_mem].mean() - bs0[~is_mem].mean()) / bs0[~is_mem].mean())
        print(f"  [ViT-MAE {arm}] trained in {(time.time()-t0)/60:.1f}m | drift_d0={drift_d0:+.4f}", flush=True)

        for dx in PIX_SHIFTS:
            pl_d = pl0 if dx == 0 else _mae_per_image_mse(model, eval_imgs, dx, fixed_noises, device)
            bs_d = base_by_dx[dx]
            ref = bs_d - pl_d
            sdiff = pl_d - pl0
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
            r_raw = _metrics((-pl_d)[is_mem], (-pl_d)[~is_mem])
            rows.append(dict(
                modality="vision", model="vit-mae-base", period=16, arm=arm, shift=int(dx),
                drift_d0=drift_d0,
                mem_loss=float(pl_d[is_mem].mean()), non_loss=float(pl_d[~is_mem].mean()),
                raw_auc=r_raw["auc"], raw_tpr1=r_raw["tpr1"],
                ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            ))
        for chk in (0, 1, 8, 16, 24, 32, 48, 64):
            r = [x for x in rows if x["model"] == "vit-mae-base" and x["arm"] == arm and x["shift"] == chk][0]
            print(f"    dx={chk:2d}: ref={r['ref_auc']:.3f} ({100*r['ref_tpr1']:4.1f}%) | shift_diff={r['shift_diff_auc']:.3f} ({100*r['shift_diff_tpr1']:4.1f}%)", flush=True)
        del model, opt; torch.cuda.empty_cache()
    return rows


# ==============================================================================
# 3. VISION PART B: ViT-base-patch16-224 (Supervised Classification CE Loss!)
# ==============================================================================
@torch.no_grad()
def _vit_cls_loss(model, imgs_u8, labs, dx, device, bs=64):
    model.eval()
    N = len(imgs_u8)
    x0 = np.full(N, 16 + dx, dtype=np.int64)
    y0 = np.full(N, 48, dtype=np.int64)
    out_l = []
    for s in range(0, N, bs):
        e = min(N, s + bs)
        px = torch.tensor(_crop_norm(imgs_u8[s:e], x0[s:e], y0[s:e]), device=device)
        yb = torch.tensor(labs[s:e], dtype=torch.long, device=device)
        logits = model(pixel_values=px).logits.float()
        ce = F.cross_entropy(logits, yb, reduction="none")
        out_l.append(ce.cpu().numpy())
    return np.concatenate(out_l).astype(np.float64)


def run_vit_cls(imgs, labs, n_classes, device):
    print("\n=== [Cross-Modal 2/3] ViT-base-patch16-224 (supervised Food101 classification) ===", flush=True)
    mem_imgs, mem_labs = imgs[:250], labs[:250]
    non_imgs, non_labs = imgs[250:500], labs[250:500]
    bg_imgs, bg_labs = imgs[500:], labs[500:]
    eval_imgs = np.concatenate([mem_imgs, non_imgs], axis=0)
    eval_labs = np.concatenate([mem_labs, non_labs], axis=0)
    is_mem = np.array([True] * len(mem_imgs) + [False] * len(non_imgs))

    # First warm-start the classification head on background-only Food101 (300 steps) so base_m is a real Food101 classifier!
    base_m = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224", num_labels=n_classes, ignore_mismatched_sizes=True, local_files_only=True
    ).to(device)
    base_m.train()
    opt0 = torch.optim.AdamW(base_m.parameters(), lr=5e-5, weight_decay=0.01)
    rng0 = np.random.default_rng(7)
    for step in range(300):
        b_i = rng0.integers(len(bg_imgs), size=64)
        x0 = rng0.integers(0, 96, size=64); y0 = rng0.integers(0, 96, size=64)
        px = torch.tensor(_crop_norm(bg_imgs[b_i], x0, y0), device=device)
        yb = torch.tensor(bg_labs[b_i], dtype=torch.long, device=device)
        loss = base_m(pixel_values=px, labels=yb).loss
        opt0.zero_grad(set_to_none=True); loss.backward(); opt0.step()
    base_m.eval()
    base_state = {k: v.cpu().clone() for k, v in base_m.state_dict().items()}
    bs0 = _vit_cls_loss(base_m, eval_imgs, eval_labs, 0, device)
    base_by_dx = {dx: (bs0 if dx == 0 else _vit_cls_loss(base_m, eval_imgs, eval_labs, dx, device)) for dx in PIX_SHIFTS}
    print(f"  [ViT-cls] warm-started Food101 base classifier (eval CE={bs0.mean():.3f})", flush=True)

    rows = []
    for arm in ("fixed_crop", "random_crop"):
        t0 = time.time()
        model = base_m
        model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        rng = np.random.default_rng(100 if arm == "fixed_crop" else 101)
        pl_idx = np.repeat(np.arange(len(mem_imgs)), 32)  # 32 copies = 8,000 planted -> 250 plant + 40 cooldown
        rng.shuffle(pl_idx)
        bs, n_pl = 64, 32
        plant_steps = len(pl_idx) // n_pl
        total_steps = plant_steps + 40

        for step in range(total_steps):
            cur_lr = cosine_lr(step, total_steps, 2e-5, warmup=30)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            if step < plant_steps:
                p_i = pl_idx[step * n_pl: (step + 1) * n_pl]
                b_i = rng.integers(len(bg_imgs), size=bs - n_pl)
                batch_u8 = np.concatenate([mem_imgs[p_i], bg_imgs[b_i]], axis=0)
                yb = np.concatenate([mem_labs[p_i], bg_labs[b_i]], axis=0)
            else:
                b_i = rng.integers(len(bg_imgs), size=bs)
                batch_u8 = bg_imgs[b_i]; yb = bg_labs[b_i]

            if arm == "fixed_crop":
                x0 = np.full(bs, 16, dtype=np.int64); y0 = np.full(bs, 48, dtype=np.int64)
                if step < plant_steps:
                    x0[n_pl:] = rng.integers(0, 96, size=bs - n_pl)
                    y0[n_pl:] = rng.integers(0, 96, size=bs - n_pl)
                else:
                    x0 = rng.integers(0, 96, size=bs); y0 = rng.integers(0, 96, size=bs)
            else:
                x0 = rng.integers(0, 96, size=bs); y0 = rng.integers(0, 96, size=bs)

            px = torch.tensor(_crop_norm(batch_u8, x0, y0), device=device)
            loss = model(pixel_values=px, labels=torch.tensor(yb, dtype=torch.long, device=device)).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        model.eval()
        pl0 = _vit_cls_loss(model, eval_imgs, eval_labs, 0, device)
        drift_d0 = float(pl0[~is_mem].mean() - bs0[~is_mem].mean())
        print(f"  [ViT-cls {arm}] trained in {(time.time()-t0)/60:.1f}m | drift_d0={drift_d0:+.4f}", flush=True)
        for dx in PIX_SHIFTS:
            pl_d = pl0 if dx == 0 else _vit_cls_loss(model, eval_imgs, eval_labs, dx, device)
            bs_d = base_by_dx[dx]
            ref = bs_d - pl_d
            ref_lr = np.log(np.maximum(bs_d, 1e-8) / np.maximum(pl_d, 1e-8))
            sdiff = pl_d - pl0
            sdiff_lr = np.log(np.maximum(pl_d, 1e-8) / np.maximum(pl0, 1e-8))
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_ref_lr = _metrics(ref_lr[is_mem], ref_lr[~is_mem])
            r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
            r_sd_lr = _metrics(sdiff_lr[is_mem], sdiff_lr[~is_mem])
            r_raw = _metrics((-pl_d)[is_mem], (-pl_d)[~is_mem])
            rows.append(dict(
                modality="vision", model="vit-base-cls", period=16, arm=arm, shift=int(dx),
                drift_d0=drift_d0,
                mem_loss=float(pl_d[is_mem].mean()), non_loss=float(pl_d[~is_mem].mean()),
                raw_auc=r_raw["auc"], raw_tpr1=r_raw["tpr1"],
                ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                ref_logratio_auc=r_ref_lr["auc"], ref_logratio_tpr1=r_ref_lr["tpr1"],
                shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
                shift_diff_logratio_auc=r_sd_lr["auc"], shift_diff_logratio_tpr1=r_sd_lr["tpr1"],
            ))
        for chk in (0, 1, 8, 16, 24, 32, 48, 64):
            r = [x for x in rows if x["model"] == "vit-base-cls" and x["arm"] == arm and x["shift"] == chk][0]
            print(f"    dx={chk:2d}: ref={r['ref_auc']:.3f} ({100*r['ref_tpr1']:4.1f}%) | shift_diff={r['shift_diff_auc']:.3f} ({100*r['shift_diff_tpr1']:4.1f}%)", flush=True)
    del base_m; torch.cuda.empty_cache()
    return rows


# ==============================================================================
# 4. AUDIO PART: AST (Audio Spectrogram Transformer, patch=16, time_stride=10!)
# ==============================================================================
def load_esc50_specs():
    fe = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593", local_files_only=True)
    dfs = []
    for fn in ["data/train-00000-of-00002-2f1ab7b824ec751f.parquet", "data/train-00001-of-00002-27425e5c1846b494.parquet"]:
        p = hf_hub_download("ashraq/esc50", fn, repo_type="dataset", local_files_only=True)
        dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)
    specs, labs = [], []
    for row in df.itertuples(index=False):
        sr, wav = wavfile.read(io.BytesIO(row.audio["bytes"]))
        w = wav.astype(np.float32) / 32768.0
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != 16000:
            w = resample_poly(w, 160, sr // 100).astype(np.float32)
        sp = fe(w, sampling_rate=16000, return_tensors="np").input_values[0]  # (1024, 128)
        specs.append(sp.astype(np.float32))
        labs.append(int(row.target))
    specs = np.stack(specs, axis=0)
    labs = np.asarray(labs, dtype=np.int64)
    print(f"[ESC-50] loaded {len(specs)} audio spectrograms {specs.shape}, 50 classes", flush=True)
    return specs, labs


def _shift_spec(specs, dt_arr):
    """Shift spectrogram time axis right by dt frames (padding left with clip's silent floor value)."""
    B, T, F_dim = specs.shape
    out = np.empty_like(specs)
    for i in range(B):
        dt = int(dt_arr[i])
        if dt == 0:
            out[i] = specs[i]
        else:
            fill = specs[i, -1:]
            out[i, :dt] = fill
            out[i, dt:] = specs[i, :-dt]
    return out


@torch.no_grad()
def _ast_loss(model, specs, labs, dt, device, bs=32):
    model.eval()
    N = len(specs)
    dt_arr = np.full(N, dt, dtype=np.int64)
    out_l = []
    for s in range(0, N, bs):
        e = min(N, s + bs)
        x = torch.tensor(_shift_spec(specs[s:e], dt_arr[s:e]), device=device)
        yb = torch.tensor(labs[s:e], dtype=torch.long, device=device)
        logits = model(input_values=x).logits.float()
        out_l.append(F.cross_entropy(logits, yb, reduction="none").cpu().numpy())
    return np.concatenate(out_l).astype(np.float64)


def run_ast_audio(device):
    print("\n=== [Cross-Modal 3/3] AST Audio Spectrogram Transformer (patch=16, time_stride=10) ===", flush=True)
    specs, labs = load_esc50_specs()
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(specs))
    specs, labs = specs[perm], labs[perm]

    # 250 members + 250 non-members + 1500 background
    mem_s, mem_l = specs[:250], labs[:250]
    non_s, non_l = specs[250:500], labs[250:500]
    bg_s, bg_l = specs[500:], labs[500:]
    eval_s = np.concatenate([mem_s, non_s], axis=0)
    eval_l = np.concatenate([mem_l, non_l], axis=0)
    is_mem = np.array([True] * len(mem_s) + [False] * len(non_s))

    # Warm-start ESC-50 50-class head on background clips (250 steps)
    base_m = ASTForAudioClassification.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593", num_labels=50, ignore_mismatched_sizes=True, local_files_only=True
    ).to(device)
    base_m.train()
    opt0 = torch.optim.AdamW(base_m.parameters(), lr=5e-5, weight_decay=0.01)
    for step in range(250):
        b_i = rng.integers(len(bg_s), size=32)
        dt_r = rng.integers(0, 60, size=32)
        x = torch.tensor(_shift_spec(bg_s[b_i], dt_r), device=device)
        yb = torch.tensor(bg_l[b_i], dtype=torch.long, device=device)
        loss = base_m(input_values=x, labels=yb).loss
        opt0.zero_grad(set_to_none=True); loss.backward(); opt0.step()
    base_m.eval()
    base_state = {k: v.cpu().clone() for k, v in base_m.state_dict().items()}
    bs0 = _ast_loss(base_m, eval_s, eval_l, 0, device)
    base_by_dt = {dt: (bs0 if dt == 0 else _ast_loss(base_m, eval_s, eval_l, dt, device)) for dt in AUDIO_SHIFTS}
    print(f"  [AST] warm-started ESC-50 base classifier (eval CE={bs0.mean():.3f})", flush=True)

    rows = []
    for arm in ("fixed_window", "random_shift"):
        t0 = time.time()
        model = base_m
        model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        rng_a = np.random.default_rng(200 if arm == "fixed_window" else 201)
        pl_idx = np.repeat(np.arange(len(mem_s)), 32)  # 8000 planted -> 500 plant + 40 cooldown at bs=32, n_pl=16
        rng_a.shuffle(pl_idx)
        bs, n_pl = 32, 16
        plant_steps = len(pl_idx) // n_pl
        total_steps = plant_steps + 40

        for step in range(total_steps):
            cur_lr = cosine_lr(step, total_steps, 2e-5, warmup=40)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            if step < plant_steps:
                p_i = pl_idx[step * n_pl: (step + 1) * n_pl]
                b_i = rng_a.integers(len(bg_s), size=bs - n_pl)
                bx = np.concatenate([mem_s[p_i], bg_s[b_i]], axis=0)
                yb = np.concatenate([mem_l[p_i], bg_l[b_i]], axis=0)
            else:
                b_i = rng_a.integers(len(bg_s), size=bs)
                bx = bg_s[b_i]; yb = bg_l[b_i]

            if arm == "fixed_window":
                dt_b = np.zeros(bs, dtype=np.int64)
                if step < plant_steps:
                    dt_b[n_pl:] = rng_a.integers(0, 60, size=bs - n_pl)
                else:
                    dt_b = rng_a.integers(0, 60, size=bs)
            else:
                dt_b = rng_a.integers(0, 60, size=bs)

            x = torch.tensor(_shift_spec(bx, dt_b), device=device)
            loss = model(input_values=x, labels=torch.tensor(yb, dtype=torch.long, device=device)).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        model.eval()
        pl0 = _ast_loss(model, eval_s, eval_l, 0, device)
        drift_d0 = float(pl0[~is_mem].mean() - bs0[~is_mem].mean())
        print(f"  [AST {arm}] trained in {(time.time()-t0)/60:.1f}m | drift_d0={drift_d0:+.4f}", flush=True)
        for dt in AUDIO_SHIFTS:
            pl_d = pl0 if dt == 0 else _ast_loss(model, eval_s, eval_l, dt, device)
            bs_d = base_by_dt[dt]
            ref = bs_d - pl_d
            sdiff = pl_d - pl0
            r_ref = _metrics(ref[is_mem], ref[~is_mem])
            r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
            r_raw = _metrics((-pl_d)[is_mem], (-pl_d)[~is_mem])
            rows.append(dict(
                modality="audio", model="ast-audioset", period=10, arm=arm, shift=int(dt),
                drift_d0=drift_d0,
                mem_loss=float(pl_d[is_mem].mean()), non_loss=float(pl_d[~is_mem].mean()),
                raw_auc=r_raw["auc"], raw_tpr1=r_raw["tpr1"],
                ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
            ))
        for chk in (0, 1, 5, 10, 15, 20, 30, 40, 50):
            r = [x for x in rows if x["model"] == "ast-audioset" and x["arm"] == arm and x["shift"] == chk][0]
            print(f"    dt={chk:2d}: ref={r['ref_auc']:.3f} ({100*r['ref_tpr1']:4.1f}%) | shift_diff={r['shift_diff_auc']:.3f} ({100*r['shift_diff_tpr1']:4.1f}%)", flush=True)
    del base_m; torch.cuda.empty_cache()
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_cross_modal_vision_audio.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        imgs, labs, n_classes = load_food101_320(n_total=2600, seed=0)
        if os.environ.get("ONLY_VIT_CLS") == "1":
            cls_rows = run_vit_cls(imgs, labs, n_classes, device)
            pd.DataFrame(cls_rows).to_csv(OUT_DIR / "vit_cls_logratio.csv", index=False)
            record.note("elapsed_min", round((time.time() - t0) / 60, 2))
            print(f"\nViT-cls log-ratio re-check finished in {(time.time()-t0)/60:.1f}m!", flush=True)
            return
        all_rows = []
        all_rows.extend(run_vit_mae(imgs, device))
        pd.DataFrame(all_rows).to_csv(OUT_DIR / "cross_modal_comb.csv", index=False)

        all_rows.extend(run_vit_cls(imgs, labs, n_classes, device))
        pd.DataFrame(all_rows).to_csv(OUT_DIR / "cross_modal_comb.csv", index=False)

        all_rows.extend(run_ast_audio(device))
        res = pd.DataFrame(all_rows)
        res.to_csv(OUT_DIR / "cross_modal_comb.csv", index=False)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nCross-modal Vision + Audio finished in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
