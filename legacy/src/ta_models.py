"""Quantile forecasters for the TSFMAudit comparison: Chronos-Bolt, TiRex, TimesFM-2.0 (docs/tsfmaudit-plan.md).

Each wrapper has the same interface as codec_q.TimesFMScorer:

    model = load("amazon/chronos-bolt-base")
    quantiles = model.predict(contexts, horizon=24)    # one (9, horizon) float32 array per context, levels 0.1-0.9

`force` (optional, Bolt and TiRex): an (N, 2) array of (loc, scale) per context to normalize it with instead of the
model's own statistics ("shared" scaling); NaN rows keep the model's own. Contexts are 1-d float arrays of any length up to 2048 (NaN = missing). Every model normalizes each input itself
over its whole context ("native" scaling; for TimesFM-2.0 over the first patch, see below), so a prefix that was
affinely matched to the own history ("matched" scaling, codec_q-style) leaves the target's normalization nearly
unchanged on every model. Only the 9 levels 0.1-0.9 are used: all three models output exactly these.
"""

import numpy as np
import torch

from codec_q import LEVELS9, ForcedNorm

LEVELS = [float(x) for x in LEVELS9]


def _batches(items, size):
    for b in range(0, len(items), size):
        yield b, items[b:b + size]


def _left_pad(contexts, multiple=1):
    width = max(len(c) for c in contexts)
    width = -(-width // multiple) * multiple
    out = np.full((len(contexts), width), np.nan, dtype=np.float32)
    for r, c in enumerate(contexts):
        out[r, width - len(c):] = c
    return out


class BoltForecaster:
    """amazon/chronos-bolt-*: encoder-decoder (T5) on patches of 16, direct multi-step quantile output (9 levels).

    Through ChronosBoltPipeline.predict_quantiles, asking for exactly the model's own levels (no interpolation).
    Normalization: mean and std over the whole observed context (as Chronos-2)."""

    def __init__(self, name="amazon/chronos-bolt-base", device=None, batch_size=512):
        from chronos import BaseChronosPipeline
        self.pipe = BaseChronosPipeline.from_pretrained(name, device_map=device or _device(),
                                                        dtype=torch.float32)
        assert [round(q, 2) for q in self.pipe.quantiles] == LEVELS, self.pipe.quantiles
        if not isinstance(self.pipe.model.instance_norm, ForcedNorm):
            self.pipe.model.instance_norm = ForcedNorm(self.pipe.model.instance_norm)
        self.batch_size = batch_size

    @torch.no_grad()
    def predict(self, contexts, horizon=24, force=None):
        out = [None] * len(contexts)
        norm = self.pipe.model.instance_norm
        for b, chunk in _batches(list(contexts), self.batch_size):
            norm.forced = _forced(force, b, len(chunk))
            try:
                q, _ = self.pipe.predict_quantiles([torch.tensor(c, dtype=torch.float32) for c in chunk],
                                                   prediction_length=horizon, quantile_levels=LEVELS)
            finally:
                norm.forced = None
            q = q.float().cpu().numpy()                     # (B, horizon, 9)
            for r in range(len(chunk)):
                out[b + r] = q[r].T.astype(np.float32)
        return out


class TiRexForecaster:
    """NX-AI/TiRex (xLSTM, patch 32, 9 levels), torch backend: the CUDA-kernel backend compiles at run time and the
    job image has no compiler. The torch backend runs the sLSTM recurrence in bf16 (reported).
    Normalization: mean and std over the whole (NaN-padded) context."""

    def __init__(self, name="NX-AI/TiRex", device=None, batch_size=512):
        from tirex import load_model
        self.model = load_model(name, device=device or _device(), backend="torch")
        self.batch_size = batch_size
        scaler = self.model.tokenizer.scaler
        own = scaler.get_loc_scale
        self.forced = None

        def get_loc_scale(x, eps=1e-5):                    # the model's scaler, with forced rows where given
            state = own(x, eps)
            if self.forced is None:
                return state
            f_loc, f_scale = (t.to(state.loc) for t in self.forced)
            return type(state)(loc=torch.where(torch.isnan(f_loc), state.loc, f_loc),
                               scale=torch.where(torch.isnan(f_scale), state.scale, f_scale))

        scaler.get_loc_scale = get_loc_scale

    @torch.no_grad()
    def predict(self, contexts, horizon=24, force=None):
        out = [None] * len(contexts)
        for b, chunk in _batches(list(contexts), self.batch_size):
            x = torch.tensor(_left_pad(chunk))
            self.forced = _forced(force, b, len(chunk))
            try:
                q, _ = self.model.forecast(context=x, prediction_length=horizon)
            finally:
                self.forced = None
            q = torch.as_tensor(q).float().cpu().numpy()     # (B, horizon, 9)
            for r in range(len(chunk)):
                out[b + r] = q[r].T.astype(np.float32)
        return out


class TimesFM2Forecaster:
    """google/timesfm-2.0-500m-pytorch through transformers' TimesFmModelForPrediction (the original timesfm<=1.3
    package needs Python < 3.12). Decoder-only, patch 32, output patch 128; full_predictions[..., 0] is the mean and
    [..., 1:10] the 9 quantile levels. Frequency class 0 for every input, as TSFMAudit's own probe
    (sft_timesfm.py:310). Normalization: TimesFM-2.0 normalizes by the mean/std of the FIRST patch of the input
    (32 values), so with a prefix the normalization comes from the prefix's first values: only "matched" prefixes
    keep the target's representation comparable."""

    def __init__(self, name="google/timesfm-2.0-500m-pytorch", device=None, batch_size=256):
        from transformers import TimesFmModelForPrediction
        self.device = device or _device()
        self.model = TimesFmModelForPrediction.from_pretrained(name, dtype=torch.float32).to(self.device).eval()
        self.batch_size = batch_size

    @torch.no_grad()
    def predict(self, contexts, horizon=24, force=None):
        if force is not None and not np.isnan(np.asarray(force, dtype=np.float64)).all():
            raise ValueError("TimesFM-2.0: forced (shared) normalization is not supported")
        out = [None] * len(contexts)
        for b, chunk in _batches(list(contexts), self.batch_size):
            past = [torch.tensor(np.nan_to_num(c), dtype=torch.float32, device=self.device) for c in chunk]
            freq = torch.zeros(len(chunk), dtype=torch.long, device=self.device)
            res = self.model(past_values=past, freq=freq, return_dict=True)
            q = res.full_predictions[:, :horizon, 1:10].float().cpu().numpy()   # (B, horizon, 9)
            for r in range(len(chunk)):
                out[b + r] = q[r].T.astype(np.float32)
        return out


def _forced(force, b, n):
    """(loc, scale) tensors of shape (n, 1) for rows b..b+n of `force` ((N, 2) array, NaN = the model's own), or None."""
    if force is None:
        return None
    f = torch.tensor(np.asarray(force, dtype=np.float32)[b:b + n])
    return f[:, :1], f[:, 1:2]


def _device():
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


FORECASTERS = {"chronos-bolt": BoltForecaster, "tirex": TiRexForecaster, "timesfm-2.0": TimesFM2Forecaster}


def load(name, **kw):
    """The wrapper for a Hugging Face model name (matched by substring)."""
    key = name.lower()
    for k, cls in FORECASTERS.items():
        if k in key:
            return cls(name, **kw)
    raise ValueError(name)
