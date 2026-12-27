"""Shared deterministic evaluation, normalization, and statistical helpers.

Centralizes the exact primitives that previously diverged across scripts:
  - stable_seed(): deterministic MD5-based seeding (replaces Python's salted hash()).
  - timesfm_norm_past(): exact finite-mask mean/std normalization shared by TimesFM train & eval.
  - delong_auc_se(): exact Hanley-McNeil / DeLong structural-component AUC & SE.
  - dataset_cluster_bootstrap_ci(): dataset-level cluster bootstrap CI (avoids window pseudoreplication).
  - period_for_dataset(): true seasonal period for sNaive calibration (48 for 30-min, 24 for hourly, etc.).
"""

import hashlib
import math
import numpy as np


def auc(a, b):
    """Exact pairwise Mann-Whitney ROC-AUC (ties = 0.5), filtering non-finite values."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if not len(a) or not len(b):
        return float("nan")
    d = a[:, None] - b[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def cosine_lr(step, total_steps, base_lr, warmup=100, min_lr=1e-6):
    """Linear warmup + cosine decay; caps min_lr <= 0.1 * base_lr so small LRs never ramp upward."""
    eff_min = min(float(min_lr), 0.1 * float(base_lr))
    if step < warmup:
        return float(base_lr) * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return eff_min + 0.5 * (float(base_lr) - eff_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def stable_seed(name: str, seed: int = 0) -> int:
    """Deterministic 32-bit integer seed independent of PYTHONHASHSEED."""
    h = hashlib.md5(f"{seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def period_for_dataset(ds: str) -> int:
    """Seasonal period used by sNaive baseline (matches dataset sampling frequency)."""
    d = ds.lower()
    if "15min" in d:
        return 96
    if "30min" in d:
        return 48
    if "daily" in d or d in ("m5", "nn5_daily", "covid_deaths", "temperature_rain"):
        return 7
    if "weekly" in d or d == "dominick":
        return 52
    if "monthly" in d:
        return 12
    if "quarterly" in d:
        return 4
    if "yearly" in d:
        return 1
    return 24


def timesfm_norm_past(x):
    """Finite-mask z-score normalization shared identically by TimesFM train_step and _forecast_q.

    Args:
        x: torch.Tensor of shape (B, L), possibly containing leading/internal NaNs.
    Returns:
        x_in: normalized tensor clamped to [-20, 20] with NaNs replaced by 0.0.
        loc: (B, 1) finite-only mean.
        sc: (B, 1) finite-only population std (ddof=0) clamped >= 1e-5.
    """
    import torch

    obs = torch.isfinite(x)
    cnt = obs.sum(dim=1, keepdim=True).clamp(min=1)
    loc = torch.where(obs, x, 0.0).sum(dim=1, keepdim=True) / cnt
    var = torch.where(obs, (x - loc) ** 2, 0.0).sum(dim=1, keepdim=True) / cnt
    sc = var.sqrt().clamp(min=1e-5)
    x_in = torch.where(obs, (x - loc) / sc, 0.0).clamp(-20.0, 20.0)
    return x_in, loc, sc


def delong_auc_se(pos, neg):
    """Exact Hanley-McNeil / DeLong structural-component variance for Mann-Whitney AUC."""
    x = np.asarray(pos, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = np.asarray(neg, dtype=np.float64)
    y = y[np.isfinite(y)]
    m, n = len(x), len(y)
    if m < 2 or n < 2:
        return np.nan, np.nan
    y_sorted = np.sort(y)
    v10 = 0.5 * (np.searchsorted(y_sorted, x, side="left") + np.searchsorted(y_sorted, x, side="right")) / n
    x_sorted = np.sort(x)
    v01 = 1.0 - 0.5 * (np.searchsorted(x_sorted, y, side="left") + np.searchsorted(x_sorted, y, side="right")) / m
    theta = float(v10.mean())
    s10 = float(np.var(v10, ddof=1))
    s01 = float(np.var(v01, ddof=1))
    se = float(np.sqrt(s10 / m + s01 / n))
    return theta, se


def dataset_cluster_bootstrap_ci(pos_vals, neg_vals, n_boot: int = 5000, seed: int = 0):
    """Bootstrap 95% CI resampling independent datasets (or pairs) with replacement."""
    p = np.asarray(pos_vals, dtype=np.float64)
    p = p[np.isfinite(p)]
    n = np.asarray(neg_vals, dtype=np.float64)
    n = n[np.isfinite(n)]
    if len(p) < 2 or len(n) < 2:
        return np.nan, np.nan, np.nan
    pt, _ = delong_auc_se(p, n)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        bp = p[rng.integers(0, len(p), size=len(p))]
        bn = n[rng.integers(0, len(n), size=len(n))]
        boots[i], _ = delong_auc_se(bp, bn)
    return pt, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
