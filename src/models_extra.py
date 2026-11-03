"""Quantile forecasters for two newer model families: Toto 2.0 (Datadog) and TiRex-2 (NX-AI).

Same interface as the wrappers in ta_models.py:

    model = load("NX-AI/TiRex-2")
    quantiles = model.predict(contexts, horizon=24)    # one (9, horizon) float32 array per context, levels 0.1-0.9

Contexts are 1-d float arrays (NaN = missing). Both families output exactly the 9 levels 0.1-0.9 (asserted at load).
`force` ((N, 2) array of (loc, scale), NaN rows = the model's own) is supported where the model normalizes a row with
one (loc, scale) pair (TiRex-2), and raises ValueError where it does not (Toto 2.0, causal per-patch statistics).

Use this module's `load` for these names: ta_models.load would match "NX-AI/TiRex-2" with its TiRex-1 wrapper.
TiRex-2 lives in the `tirex2` module (package tirex-2), TiRex-1 in `tirex` (package tirex-ts): no file overlap.
"""

import os

import numpy as np
import torch

from ta_models import LEVELS, _batches, _device, _forced

# What prefetch should download (repo, allow_patterns): exactly the files from_pretrained / load_model read.
PREFETCH = [(repo, ["config.json", "model.safetensors"]) for repo in [
    "Datadog/Toto-2.0-2.5B",                # base, pretrained without public data (model card)
    "Datadog/Toto-2.0-2.5B-FT",             # the 2.5B fine-tuned for GIFT-Eval (includes the GIFT-Eval train split)
    "Datadog/Toto-2.0-22m",                 # small sibling, for local CPU tests
    "NX-AI/TiRex-2",                        # pretrained on chronos_datasets + lotsa_data
    "NX-AI/TiRex-2-gifteval-zs",            # excludes any overlap with GiftEval and GiftEvalPretrain
    "NX-AI/TiRex-2-gifteval-pretrain",      # like -zs, but GiftEvalPretrain included
    "NX-AI/TiRex-2-fevbench",               # excludes the fev-bench datasets
]]


class TotoForecaster:
    """Datadog/Toto-2.0-* (decoder-only patched transformer, patch 32, quantile head with the 9 levels 0.1-0.9).

    Called like the package's own GluonTS adapter (toto2.Toto2GluonTSModel): missing values are forward-filled
    (leading ones set to 0) and marked unobserved, shorter contexts are left-padded as unobserved to a multiple of 32,
    one pass for the whole horizon (horizon <= 64 = 2 patches, contiguous patch masking), `scaler_fallback_min_obs=8`
    and `quantile_real_cap_k=1e4` (the adapter's defaults). fp32 weights.

    Normalization: causal and per patch (PatchedCausalStdScaler). Every input patch is standardized with the mean
    and std (ddof 1) of ALL observed values from the start of the context up to the end of that patch, then arcsinh.
    The output is mapped back with the statistics of the whole observed context. So the target's own patches are
    normalized with statistics that include any prefix in front of it: only "matched" prefixes keep them close to
    the no-prefix ones. There is no single (loc, scale) per row, so `force` raises ValueError.
    """

    def __init__(self, name="Datadog/Toto-2.0-22m", device=None, batch_size=256):
        from toto2 import Toto2Model
        self.device = device or _device()
        self.model = Toto2Model.from_pretrained(name).to(self.device).eval()
        assert [round(q, 2) for q in self.model.output_head.knots] == LEVELS, self.model.output_head.knots
        self.patch = self.model.config.patch_size
        self.batch_size = batch_size

    @torch.no_grad()
    def predict(self, contexts, horizon=24, force=None):
        if force is not None and not np.isnan(np.asarray(force, dtype=np.float64)).all():
            raise ValueError("Toto 2.0: forced (shared) normalization is not supported (causal per-patch scaler)")
        out = [None] * len(contexts)
        for b, chunk in _batches(list(contexts), self.batch_size):
            width = -(-max(len(c) for c in chunk) // self.patch) * self.patch
            target = np.zeros((len(chunk), 1, width), dtype=np.float32)
            mask = np.zeros((len(chunk), 1, width), dtype=bool)
            for r, c in enumerate(chunk):
                c = np.asarray(c, dtype=np.float32)
                observed = ~np.isnan(c)
                target[r, 0, width - len(c):] = _ffill(c)
                mask[r, 0, width - len(c):] = observed
            inputs = {"target": torch.tensor(target, device=self.device),
                      "target_mask": torch.tensor(mask, device=self.device),
                      "series_ids": torch.zeros(len(chunk), 1, dtype=torch.long, device=self.device)}
            q = self.model.forecast(inputs, horizon, decode_block_size=None, has_missing_values=True,
                                    scaler_fallback_min_obs=8, quantile_real_cap_k=1e4)
            q = q.float().cpu().numpy()                     # (9, B, 1, horizon)
            for r in range(len(chunk)):
                out[b + r] = q[:, r, 0, :].astype(np.float32)
        return out


class TiRex2Forecaster:
    """NX-AI/TiRex-2* (bidirectional xLSTM, mLSTM and sLSTM blocks with attention across variates, patch 32,
    9 levels 0.1-0.9), univariate use: one target row per context, no covariates.

    Through TiRex2.predict with each checkpoint's own defaults (config.json), which differ between the repos:
      NX-AI/TiRex-2, -fevbench (the same weights, tensor for tensor): context window 2048 + 320, arcsinh after
        standardizing, binary-aware, trend differencing on, no sign-flip pass.
      -gifteval-zs, -gifteval-pretrain: context window 8192 + 928 (about 7x slower), no arcsinh, not binary-aware,
        no differencing, sign-flip averaging on (a second pass on -x, quantiles mirrored, the two averaged).
    Every context is left-padded with NaN to the full window (`pad_context=True`), so a forecast does not depend on
    the other contexts in the batch. Kernels: the native PyTorch ones on every device (the model is built for "cpu"
    and then moved), as the TiRex-1 wrapper's torch backend: the CUDA ones compile at run time and the job image has
    no compiler. The sLSTM recurrence runs in bf16 (the package's setting). The package wraps its MLP blocks in
    torch.compile; they run eagerly here (same output on CPU, checked; compiling needs a C++ compiler and deadlocked
    on the Mac through a second OpenMP runtime from conda).

    Normalization: one (loc, scale) per row: mean and std (ddof 0, as codec_q.native_loc_scale) of the observed
    values of the whole context (then arcsinh, and series of only 0/1 values left unscaled, where the config says
    so). With differencing on, a trend test on the whole context (OLS on the z-scored values: |slope| * length >= 1.5
    and R^2 >= 0.87) first decides whether the row is replaced by its first difference; the forecast is then
    integrated back from the last value. After the model, the spread around the median is rescaled by a fixed
    horizon-dependent factor (the package's band calibration). A prefix in front of the target thus changes the
    statistics and possibly the trend decision. `force` replaces (loc, scale) of a row (and (-loc, scale) in the
    sign-flip pass); a forced row that the trend test differences raises ValueError (the forced statistics would be
    applied to the differences), unless built with tta_diff=False.
    """

    def __init__(self, name="NX-AI/TiRex-2", device=None, batch_size=256, tta_diff=None, pad_context=True):
        # flashrnn (TiRex-2's sLSTM) reads CUDA_HOME at import time whenever a GPU is visible, and the job image has no
        # CUDA toolkit. The model is built with the pure-PyTorch "vanilla" backend (device="cpu" below), which never
        # compiles anything, so a placeholder path is enough (job 581 failed on this import).
        os.environ.setdefault("CUDA_HOME", "/nonexistent-cuda-home")
        from tirex2.model.component.residual_block import ResidualBlock
        for attr in ("__call__", "_call_impl"):             # undo the class-level torch.compile (see docstring)
            if attr in vars(ResidualBlock):
                delattr(ResidualBlock, attr)
        from tirex2 import load_model
        self.device = device or _device()
        self.model = load_model(name, device="cpu").model   # the TiRex2 module (native kernels)
        self.model.to(self.device)
        assert [round(float(q), 2) for q in self.model.quantiles] == LEVELS, self.model.quantiles
        self.tta_diff = self.model.tta_diff if tta_diff is None else tta_diff
        self.pad_context = pad_context
        self.batch_size = batch_size
        self.forced = None
        scaler = self.model.scaler
        own = scaler.scale

        def scale(x):                                       # the model's scaler, with forced rows where given
            scaled, (loc, sc, is_binary) = own(x)
            if self.forced is None:
                return scaled, (loc, sc, is_binary)
            f_loc, f_scale = (t.to(loc) for t in self.forced)
            assert f_loc.shape == loc.shape, (f_loc.shape, loc.shape)
            use = ~torch.isnan(f_loc)
            loc, sc = torch.where(use, f_loc, loc), torch.where(use, f_scale, sc)
            z = (x - loc) / sc
            if is_binary is not None:
                is_binary = is_binary & ~use
            if scaler.use_arcsinh:
                z = torch.where(is_binary, z, torch.arcsinh(z)) if is_binary is not None else torch.arcsinh(z)
            return z, (loc, sc, is_binary)

        scaler.scale = scale

    @torch.no_grad()
    def predict(self, contexts, horizon=24, force=None):
        out = [None] * len(contexts)
        for b, chunk in _batches(list(contexts), self.batch_size):
            series = [torch.tensor(np.asarray(c, dtype=np.float32))[None] for c in chunk]
            forced = _forced(force, b, len(chunk))
            if forced is not None and self.tta_diff:
                rows = (~torch.isnan(forced[0][:, 0])).nonzero()[:, 0].tolist()
                differenced = [b + r for r in rows if self.model.postprocessor._detect_trends(series[r])[0]]
                if differenced:
                    raise ValueError(f"TiRex-2: forced normalization on differenced (trending) rows {differenced}")
            if forced is None:                              # the package's own path (incl. its sign-flip pass)
                f = self._run(series, horizon, None, sign_flip=None)
            else:                                           # its sign-flip pass by hand, with -loc for -x
                f = self._run(series, horizon, forced, sign_flip=False)
                if self.model.tta_sign_flip:
                    g = self._run([-s for s in series], horizon, (-forced[0], forced[1]), sign_flip=False)
                    complement = self.model._complement_indices()
                    f = [(a + -c.index_select(1, complement)) / 2 for a, c in zip(f, g)]
            for r in range(len(chunk)):
                out[b + r] = f[r][0].float().cpu().numpy().astype(np.float32)   # (9, horizon)
        return out

    def _run(self, series, horizon, forced, sign_flip):
        from tirex2 import TimeseriesType
        self.forced = forced
        try:
            return self.model.predict([TimeseriesType(target=s, past_covariates=None, future_covariates=None)
                                       for s in series], horizon, tta_sign_flip=sign_flip, tta_diff=self.tta_diff,
                                      pad_context=self.pad_context)
        finally:
            self.forced = None


def _ffill(c):
    """Forward-fill NaN (leading NaN -> 0), as toto2.model.ffill_imputation."""
    idx = np.where(np.isnan(c), 0, np.arange(len(c)))
    np.maximum.accumulate(idx, out=idx)
    filled = c[idx]
    return np.nan_to_num(filled, nan=0.0)


FORECASTERS = {"toto-2": TotoForecaster, "tirex-2": TiRex2Forecaster}


def load(name, **kw):
    """The wrapper for a Hugging Face model name (matched by substring)."""
    key = name.lower()
    for k, cls in FORECASTERS.items():
        if k in key:
            return cls(name, **kw)
    raise ValueError(name)
