"""CoDeC on quantile models (Chronos-2, TimesFM-2.5): quantile forecasts of a target's future with and without context.

Chronos-T5 gave a log-prob per future step; these models give quantiles. The score of a forecast is the scaled
quantile loss (a CRPS approximation) of the true future, per step (docs/quantile-plan.md, section 4):

    loss_t = (2 / Q) * sum over levels |(y_t - q_t) * (1[y_t <= q_t] - level)| / s,   s = mean |own history|

Two ways to put context in front of a target (docs/quantile-plan.md, section 5):
  prefix  values glued in front of the own history, in the same row (as on Chronos-T5). With "shared" scaling, the
          row is normalized with the target's own-history mean and std (forced), so the target's normalized values
          are the same as without context; with "native" scaling, the model normalizes the whole row itself.
  group   (Chronos-2 only) other series as extra rows sharing the target's group id: the way Chronos-2 reads related
          series. Each row keeps its own normalization; context rows may carry their future as known covariates.

    model = load_chronos2("autogluon/chronos-2")
    task = Task([Row(history)])                                    # the target alone
    task = Task([Row(history), Row(h2, future_cov=f2)])            # with one example in its group
    quantiles = predict_chronos2(model, [task])                    # one (21, 64) array per task
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from codec import context_order, pick_device  # noqa: F401  (re-exported for notebooks)

HORIZON = 64                       # every target's future is at most 64 values
LEVELS9 = np.round(np.arange(0.1, 1.0, 0.1), 2)   # the levels every model shares (TimesFM-2.5 has only these)
LEVELS13 = np.round(np.r_[0.01, 0.05, LEVELS9, 0.95, 0.99], 2)   # the levels of every Chronos-2 variant (small and
                                                                  # synth have only these; the 120M model has 21)


# ---------------------------------------------------------------- scores

def own_scale(history):
    """Chronos-T5's scale (mean |value| of the observed history), used to make losses comparable across targets."""
    values = np.abs(history[~np.isnan(history)])
    scale = float(values.mean()) if len(values) else 0.0
    return scale if scale > 0 else 1.0


def scaled_qloss(quantiles, future, levels, scale):
    """Per future step: (2/Q) * sum over levels of the pinball loss, divided by the target's scale.

    quantiles: (Q, >= k) forecast in original units; future: (k,) true values; levels: (Q,).
    """
    k = len(future)
    q = np.asarray(quantiles, dtype=np.float64)[:, :k]
    y = np.asarray(future, dtype=np.float64)[None, :]
    lv = np.asarray(levels, dtype=np.float64)[:, None]
    pinball = np.abs((y - q) * ((y <= q).astype(np.float64) - lv))
    return (2.0 * pinball.mean(axis=0) / scale).astype(np.float32)


def level_index(levels, wanted):
    """Positions of the wanted levels among the model's levels (exact match to 2 decimals); None if one is missing."""
    levels = np.round(np.asarray(levels, dtype=np.float64), 2)
    idx = [np.flatnonzero(levels == w) for w in np.round(wanted, 2)]
    return [int(i[0]) for i in idx] if all(len(i) for i in idx) else None


# ---------------------------------------------------------------- Chronos-2

class ForcedNorm(nn.Module):
    """Chronos-2's instance normalization, with the option to force a given mean/std on chosen rows.

    `forced` is None (every row normalized by itself) or a pair of (batch, 1) tensors whose NaN entries mean
    "normalize this row by itself". Calls that already pass loc_scale (future covariates, the inverse) are unchanged.
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.forced = None

    def forward(self, x, loc_scale=None):
        if loc_scale is None and self.forced is not None:
            _, (loc, scale) = self.inner(x)
            f_loc, f_scale = (t.to(loc) for t in self.forced)
            loc = torch.where(torch.isnan(f_loc), loc, f_loc)
            scale = torch.where(torch.isnan(f_scale), scale, f_scale)
            loc_scale = (loc, scale)
        return self.inner(x, loc_scale)

    def inverse(self, x, loc_scale, output_dtype=None):
        return self.inner.inverse(x, loc_scale, output_dtype)


def load_chronos2(name, device=None, dtype=torch.float32):
    """The Chronos-2 model (not the pipeline), in eval mode, with a ForcedNorm in place of its normalization."""
    from chronos import Chronos2Pipeline
    model = Chronos2Pipeline.from_pretrained(str(name), dtype=dtype, device_map=device or pick_device()).model.eval()
    if not isinstance(model.instance_norm, ForcedNorm):
        model.instance_norm = ForcedNorm(model.instance_norm)
    return model


def chronos2_levels(model):
    return np.asarray(model.chronos_config.quantiles, dtype=np.float64)


def native_loc_scale(values):
    """Chronos-2's own mean and std of a row (population std over the observed values; 1e-5 if constant)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return 0.0, 1.0
    loc, scale = float(v.mean()), float(np.sqrt(((v - v.mean()) ** 2).mean()))
    return loc, (scale if scale > 0 else 1e-5)


@dataclass
class Row:
    """One series in a Chronos-2 group.

    context:    past values (prefix + own history for a target row; history for a context row), NaN = missing
    future_cov: known future values of a context row (aligned with the target's future), or None
    force:      (loc, scale) to normalize the row with, or None for the model's own normalization
    """
    context: np.ndarray
    future_cov: np.ndarray | None = None
    force: tuple | None = None


@dataclass
class Task:
    """A target row (rows[0]) and the context rows that share its group."""
    rows: list = field(default_factory=list)

    def length(self):
        return max(len(r.context) for r in self.rows)


def _pad_left(values, width):
    out = np.full(width, np.nan, dtype=np.float32)
    v = np.asarray(values, dtype=np.float32)
    out[width - len(v):] = v
    return out


@torch.no_grad()
def predict_chronos2(model, tasks, horizon=HORIZON, max_rows=1024, patch=16):
    """Quantile forecast of each task's target row: one (Q, horizon) float32 array per task, in input order.

    Tasks are sorted by length and packed into batches of at most max_rows rows; every row is left-padded with NaN
    to the batch's longest context, rounded up to a multiple of the patch size (padding is masked; positions are
    counted from the end, so padding does not move the real values). Each task gets its own group id.
    """
    device = model.device
    n_patches = -(-horizon // model.chronos_config.output_patch_size)
    order = sorted(range(len(tasks)), key=lambda t: tasks[t].length())
    results = [None] * len(tasks)
    b = 0
    while b < len(order):
        batch, rows = [], 0
        while b < len(order) and (not batch or rows + len(tasks[order[b]].rows) <= max_rows):
            batch.append(order[b])
            rows += len(tasks[order[b]].rows)
            b += 1
        width = max(tasks[t].length() for t in batch)
        width = -(-width // patch) * patch
        context, fut, group, f_loc, f_scale, target_row = [], [], [], [], [], []
        for g, t in enumerate(batch):
            target_row.append(len(context))
            for r in tasks[t].rows:
                context.append(_pad_left(r.context, width))
                f = np.full(n_patches * model.chronos_config.output_patch_size, np.nan, dtype=np.float32)
                if r.future_cov is not None:
                    v = np.asarray(r.future_cov, dtype=np.float32)[: len(f)]
                    f[: len(v)] = v
                fut.append(f)
                group.append(g)
                f_loc.append(np.nan if r.force is None else r.force[0])
                f_scale.append(np.nan if r.force is None else r.force[1])
        model.instance_norm.forced = (torch.tensor(f_loc, dtype=torch.float32, device=device)[:, None],
                                      torch.tensor(f_scale, dtype=torch.float32, device=device)[:, None])
        try:
            out = model(context=torch.tensor(np.stack(context), device=device),
                        group_ids=torch.tensor(group, device=device),
                        future_covariates=torch.tensor(np.stack(fut), device=device),
                        num_output_patches=n_patches).quantile_preds
        finally:
            model.instance_norm.forced = None
        out = out[target_row, :, :horizon].float().cpu().numpy()
        for row, t in enumerate(batch):
            results[t] = out[row]
    return results


# ---------------------------------------------------------------- TimesFM-2.5

class TimesFMScorer:
    """TimesFM-2.5 through its own forecast API: quantiles 0.1-0.9 for each input series.

    Settings (docs/quantile-plan.md): normalize_inputs and force_flip_invariance as recommended; the continuous
    quantile head; quantile crossing NOT fixed (raw quantiles; each level is scored on its own); infer_is_positive OFF, so that a prefix with negative values (noise)
    does not switch output clipping on or off between conditions. TimesFM normalizes every input itself (running
    statistics over the whole context, prefix included): prefixes are always "native".
    """

    levels = LEVELS9

    def __init__(self, name="google/timesfm-2.5-200m-pytorch", max_context=1152, batch_size=256):
        import timesfm
        self.model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(name, torch_compile=False)
        self.model.compile(timesfm.ForecastConfig(
            max_context=max_context, max_horizon=128, normalize_inputs=True, use_continuous_quantile_head=True,
            force_flip_invariance=True, infer_is_positive=False, fix_quantile_crossing=False,
            per_core_batch_size=batch_size))

    def predict(self, contexts, horizon=HORIZON):
        """One (9, horizon) float32 array per input (levels 0.1 ... 0.9)."""
        # a context with no observed value crashes timesfm's own NaN interpolation (job 590: favorita_sales, seed 4,
        # target 2, whose history is all missing); such a target is dropped in every analysis (flat history), so a
        # single 0 is fed as a placeholder
        inputs = [np.asarray(c, dtype=np.float32) for c in contexts]
        inputs = [c if np.isfinite(c).any() else np.zeros(1, np.float32) for c in inputs]
        _, quantiles = self.model.forecast(horizon=horizon, inputs=inputs)
        return [q[:horizon, 1:10].T.astype(np.float32) for q in quantiles]
