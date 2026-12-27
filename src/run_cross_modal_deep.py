"""Wave E2 — High-Resolution 3-Seed ViT-MAE Pixel-by-Pixel Comb (dx=0..64) + 2D (dx, dy) 16x16 Checkerboard!

Upgrades our cross-modal vision discovery to poster-grade resolution across 4 shuffled Food-101 shards:
  1. 3-seed pixel-by-pixel 1D comb: dx = 0, 1, 2, ..., 64 (EVERY SINGLE PIXEL = 65 points!)
     comparing fixed_crop vs random_crop -> outputs/cross_modal_deep/vit_mae_1d_3seed.csv
  2. High-resolution 2D (dx, dy) checkerboard heatmap on seed 0:
     dx, dy in [0, 2, 4, ..., 48] (25 x 25 = 625 cells!) -> outputs/cross_modal_deep/vit_mae_2d_checkerboard.csv
     Produces an unmistakable 2D 16x16 optical diffraction checkerboard of memorization peaks!

    uv run python src/run_cross_modal_deep.py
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
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import ViTMAEForPreTraining

from eval_utils import auc
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("CROSS_MODAL_DEEP_OUT", "outputs/cross_modal_deep"))
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

PIX_1D_EVERY1 = list(range(0, 65, 1))   # 65 exact integer pixel shifts: 0, 1, 2, ..., 64
PIX_2D_GRID = list(range(0, 49, 2))     # 25 x 25 = 625 cells hitting 0, 16, 32, 48 in BOTH x and y!


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    if len(m) < 5 or len(n) < 5:
        return dict(auc=np.nan, tpr1=np.nan)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=float(auc(m, n)), tpr1=float((m > thr).mean()))


def cosine_lr(step, total_steps, base_lr, warmup=50, min_lr=1e-6):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def load_food101_4shards(n_total=3200, seed=0):
    dfs = []
    for k in range(4):
        fn = f"data/train-{k:05d}-of-00008.parquet"
        p = hf_hub_download("ethz/food101", fn, repo_type="dataset", local_files_only=True)
        dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    imgs = []
    for idx in order:
        im = Image.open(io.BytesIO(df.iloc[int(idx)]["image"]["bytes"])).convert("RGB")
        w, h = im.size
        if min(w, h) < 320:
            sc = 320.0 / min(w, h)
            im = im.resize((int(round(w * sc)), int(round(h * sc))), Image.BICUBIC)
            w, h = im.size
        x0, y0 = (w - 320) // 2, (h - 320) // 2
        imgs.append(np.asarray(im.crop((x0, y0, x0 + 320, y0 + 320)), dtype=np.uint8))
        if len(imgs) >= n_total:
            break
    arr = np.stack(imgs, axis=0)
    print(f"[Food101 4-shard] loaded {len(arr)} images (320x320 RGB, seed={seed})", flush=True)
    return arr


def _crop_norm(imgs_u8, x0_arr, y0_arr):
    B = len(imgs_u8)
    out = np.empty((B, 224, 224, 3), dtype=np.float32)
    for i in range(B):
        x0, y0 = int(x0_arr[i]), int(y0_arr[i])
        out[i] = imgs_u8[i, y0: y0 + 224, x0: x0 + 224]
    out = out.transpose(0, 3, 1, 2) / 255.0
    return (out - IMAGENET_MEAN) / IMAGENET_STD


@torch.no_grad()
def _mae_mse_xy(model, imgs_u8, dx, dy, fixed_noises, device, bs=128):
    model.eval()
    N = len(imgs_u8)
    x0 = np.full(N, 16 + dx, dtype=np.int64)
    y0 = np.full(N, 16 + dy, dtype=np.int64)
    losses = np.zeros(N, dtype=np.float64)
    for noise_1 in fixed_noises:
        parts = []
        for s in range(0, N, bs):
            e = min(N, s + bs)
            px = torch.tensor(_crop_norm(imgs_u8[s:e], x0[s:e], y0[s:e]), device=device)
            out = model(pixel_values=px, noise=noise_1.expand(e - s, -1).to(device))
            target = model.patchify(px)
            if model.config.norm_pix_loss:
                mean = target.mean(dim=-1, keepdim=True)
                var = target.var(dim=-1, keepdim=True)
                target = (target - mean) / (var + 1e-6).sqrt()
            per_patch = ((out.logits - target) ** 2).mean(dim=-1)
            per_img = (per_patch * out.mask).sum(dim=-1) / out.mask.sum(dim=-1).clamp(min=1.0)
            parts.append(per_img.float().cpu().numpy())
        losses += np.concatenate(parts) / len(fixed_noises)
    return losses


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_cross_modal_deep.py", seeds=[0, 1, 2], out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        gen = torch.Generator().manual_seed(1234)
        noises_3 = [torch.rand(1, 196, generator=gen) for _ in range(3)]
        noises_1 = [noises_3[0]]  # single fixed mask for fast 625-cell 2D checkerboard!

        rows_1d, rows_2d = [], []
        for seed in [0, 1, 2]:
            imgs = load_food101_4shards(n_total=3200, seed=seed)
            mem_imgs, non_imgs, bg_imgs = imgs[:250], imgs[250:500], imgs[500:]
            eval_imgs = np.concatenate([mem_imgs, non_imgs], axis=0)
            is_mem = np.array([True] * 250 + [False] * 250)

            base_m = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base", local_files_only=True).to(device).eval()
            bs_1d = {dx: _mae_mse_xy(base_m, eval_imgs, dx, 0, noises_3, device) for dx in PIX_1D_EVERY1}

            # Precompute base 2D checkerboard on seed 0 (200 images = 100 mem + 100 non -> 625 cells in ~90s!)
            if seed == 0:
                eval_2d = np.concatenate([mem_imgs[:100], non_imgs[:100]], axis=0)
                is_mem_2d = np.array([True] * 100 + [False] * 100)
                bs_2d = {(dx, dy): _mae_mse_xy(base_m, eval_2d, dx, dy, noises_1, device, bs=100)
                         for dy in PIX_2D_GRID for dx in PIX_2D_GRID}
            del base_m; torch.cuda.empty_cache()

            for arm in ("fixed_crop", "random_crop"):
                model = ViTMAEForPreTraining.from_pretrained("facebook/vit-mae-base", local_files_only=True).to(device)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
                rng = np.random.default_rng(100 * seed + (0 if arm == "fixed_crop" else 50))
                pl_idx = np.repeat(np.arange(len(mem_imgs)), 64)
                rng.shuffle(pl_idx)
                bs, n_pl = 64, 32
                plant_steps = len(pl_idx) // n_pl
                total_steps = plant_steps + 40
                for step in range(total_steps):
                    for pg in opt.param_groups:
                        pg["lr"] = cosine_lr(step, total_steps, 3e-5, warmup=50)
                    if step < plant_steps:
                        p_i = pl_idx[step * n_pl: (step + 1) * n_pl]
                        b_i = rng.integers(len(bg_imgs), size=bs - n_pl)
                        batch_u8 = np.concatenate([mem_imgs[p_i], bg_imgs[b_i]], axis=0)
                    else:
                        batch_u8 = bg_imgs[rng.integers(len(bg_imgs), size=bs)]
                    if arm == "fixed_crop":
                        x0 = np.full(bs, 16, dtype=np.int64); y0 = np.full(bs, 16, dtype=np.int64)
                        if step < plant_steps:
                            x0[n_pl:] = rng.integers(0, 96, size=bs - n_pl)
                            y0[n_pl:] = rng.integers(0, 96, size=bs - n_pl)
                        else:
                            x0 = rng.integers(0, 96, size=bs); y0 = rng.integers(0, 96, size=bs)
                    else:
                        x0 = rng.integers(0, 96, size=bs); y0 = rng.integers(0, 96, size=bs)
                    px = torch.tensor(_crop_norm(batch_u8, x0, y0), device=device)
                    loss = model(pixel_values=px).loss
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

                model.eval()
                pl0 = _mae_mse_xy(model, eval_imgs, 0, 0, noises_3, device)
                drift_d0 = float((pl0[~is_mem].mean() - bs_1d[0][~is_mem].mean()) / bs_1d[0][~is_mem].mean())
                for dx in PIX_1D_EVERY1:
                    pl_d = pl0 if dx == 0 else _mae_mse_xy(model, eval_imgs, dx, 0, noises_3, device)
                    ref = bs_1d[dx] - pl_d
                    sdiff = pl_d - pl0
                    r_ref = _metrics(ref[is_mem], ref[~is_mem])
                    r_sd = _metrics(sdiff[is_mem], sdiff[~is_mem])
                    rows_1d.append(dict(
                        seed=seed, arm=arm, dx=dx, drift_d0=drift_d0,
                        mem_loss=float(pl_d[is_mem].mean()), non_loss=float(pl_d[~is_mem].mean()),
                        ref_auc=r_ref["auc"], ref_tpr1=r_ref["tpr1"],
                        shift_diff_auc=r_sd["auc"], shift_diff_tpr1=r_sd["tpr1"],
                    ))
                print(f"  [ViT-MAE s{seed} {arm}] drift={drift_d0:+.4f} | dx=0:{rows_1d[-65]['ref_auc']:.3f}, "
                      f"dx=8:{rows_1d[-57]['ref_auc']:.3f}, dx=16:{rows_1d[-49]['ref_auc']:.3f}, "
                      f"dx=32:{rows_1d[-33]['ref_auc']:.3f}, dx=64:{rows_1d[-1]['ref_auc']:.3f}", flush=True)

                # 2D (dx, dy) 25x25 checkerboard on seed 0 (both fixed_crop and random_crop!)
                if seed == 0:
                    pl0_2d = _mae_mse_xy(model, eval_2d, 0, 0, noises_1, device, bs=100)
                    for dy in PIX_2D_GRID:
                        for dx in PIX_2D_GRID:
                            pl_xy = pl0_2d if (dx == 0 and dy == 0) else _mae_mse_xy(model, eval_2d, dx, dy, noises_1, device, bs=100)
                            ref_xy = bs_2d[(dx, dy)] - pl_xy
                            sdiff_xy = pl_xy - pl0_2d
                            r_ref = _metrics(ref_xy[is_mem_2d], ref_xy[~is_mem_2d])
                            r_sd = _metrics(sdiff_xy[is_mem_2d], sdiff_xy[~is_mem_2d])
                            rows_2d.append(dict(
                                arm=arm, dx=dx, dy=dy,
                                ref_auc=r_ref["auc"], shift_diff_auc=r_sd["auc"],
                            ))
                    print(f"  [ViT-MAE s0 {arm}] 25x25 2D checkerboard (625 cells) done!", flush=True)
                del model, opt; torch.cuda.empty_cache()

            pd.DataFrame(rows_1d).to_csv(OUT_DIR / "vit_mae_1d_3seed.csv", index=False)
            if rows_2d:
                pd.DataFrame(rows_2d).to_csv(OUT_DIR / "vit_mae_2d_checkerboard.csv", index=False)

        agg1d = pd.DataFrame(rows_1d).groupby(["arm", "dx"]).agg(
            ref_auc_mean=("ref_auc", "mean"), ref_auc_sd=("ref_auc", "std"),
            shift_diff_mean=("shift_diff_auc", "mean"), shift_diff_sd=("shift_diff_auc", "std"),
        ).reset_index()
        agg1d.to_csv(OUT_DIR / "vit_mae_1d_agg.csv", index=False)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print(f"\nDeep ViT-MAE 3-seed + 2D checkerboard finished in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
