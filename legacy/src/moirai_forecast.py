"""Moirai-1.x (Salesforce/moirai-1.0-R-*, moirai-1.1-R-*) as a quantile forecaster for measure_q
(docs/inference-validation-plan.md, section 1).

Moirai gives a mixture distribution per future step (Student-t, normal with fixed scale, negative binomial,
log-normal), not quantiles. Quantiles 0.1-0.9 come from 200 samples (seed 0); the exact log-likelihood of the true
future is available as a secondary score. Same interface as ta_models:

    model = MoiraiForecaster("Salesforce/moirai-1.1-R-small", patch_size=32)
    model.set_dataset("m4_hourly")                       # fixed patch size for the dataset's frequency
    quantiles = model.predict(contexts, horizon=64)       # one (9, horizon) float32 array per context, levels 0.1-0.9
    loglik = model.loglik(contexts, futures)              # one (len(future),) float32 array of log p(y_t) per context
    quantiles, loglik = model.forecast(contexts, 64, futures)   # both from one forward pass

Runs only in the separate environment envs/uni2ts (uni2ts pins numpy 1.26 / gluonts 0.14 / torch < 2.5; torch is
overridden to the main env's 2.14).

Choices (each one keeps the target's forecast independent of things that change between conditions):
  patch size  FIXED per dataset frequency (PATCH_SIZE / DATASET_PATCH_SIZE). uni2ts "auto" picks the patch size per
              input by a validation loss on the context, so a prefix could change the patch size.
              Patches are cut from the end of the context, so the own history's patches are the same with or
              without a prefix.
  padding     contexts of a batch are left-padded with zeros, marked as padding (past_is_pad) and unobserved, as
              uni2ts's own predictor does; padded tokens get sample id 0 and are masked out of attention and of the
              scaler. NaN inside a context = missing (0 + unobserved, as gluonts' AddObservedValuesIndicator).
  scaling     uni2ts's PackedStdScaler over the observed context values (mean, std with correction 1, + 1e-5):
              "native" normalization of the whole row (prefix included).
  samples     drawn on the device for a whole batch at once, the generator seeded with `seed + batch start`
              (batches are fixed by the length-sorted order, so results are reproducible for a given input list;
              they are not invariant to batching). The first version sampled each input on the CPU with its own
              seed reset, which was ~15x too slow for the job (13 inputs/s; job 580 cancelled). Sampling noise
              is small: on 50 m4_hourly targets (moirai-1.1-R-small), the sign of the delta (pre_same_matched - none)
              from 200 samples agreed with 20000 samples for 98-100% of targets (seeds 0-4). Quantiles =
              torch.quantile (linear interpolation, as numpy/gluonts).
  horizon     Moirai-1 predicts all future patches at once from mask tokens; the number of mask tokens
              (ceil(horizon / patch)) can change the forecast, so use one horizon (measure_q: 64) for all inputs.
"""

import math

import numpy as np
import torch

LEVELS = [round(0.1 * i, 1) for i in range(1, 10)]

# uni2ts's allowed patch sizes per frequency (transform/patch.py, DefaultPatchSizeConstraints.DEFAULT_RANGES);
# fixed choice = the smallest allowed (>= 8): the most tokens for a 128-value own history.
# S (64, 128) T (32, 128) H (32, 64) D/B/W (16, 32) M (8, 32) Q/Y (1, 8)
PATCH_SIZE = {"S": 64, "T": 32, "H": 32, "D": 16, "W": 16, "M": 8, "Q": 8, "Y": 8}

# frequency of every ts_data.CATALOGUE dataset (from the time step ts_data.load returns)
DATASET_FREQ = {
    "m4_hourly": "H", "m4_daily": "D", "m4_weekly": "W", "m4_monthly": "M", "electricity_hourly": "H",
    "electricity_weekly": "W", "kdd_cup_2018": "H", "taxi_30min": "T", "uber_tlc_hourly": "H",
    "uber_tlc_daily": "D", "rideshare": "H", "temperature_rain": "D", "taxi_1h": "H", "wind_farms_hourly": "H",
    "wind_farms_daily": "D", "solar_1h": "H", "mexico_city_bikes": "H", "traffic": "H", "m5": "D",
    "dominick": "W", "nn5_daily": "D", "fred_md": "M", "covid_deaths": "D", "tourism_monthly": "M",
    "m3_monthly": "M", "loop_seattle": "H", "sz_taxi": "H", "bitbrains_fast_storage": "H", "bitbrains_rnd": "H",
    "hierarchical_sales": "D", "restaurant": "D", "m4_quarterly": "Q", "m4_yearly": "Y", "weather": "D",
}


def freq_of_step(step):
    """uni2ts frequency letter for a time step (pandas Timedelta)."""
    seconds = step.total_seconds()
    for limit, freq in [(60, "S"), (3600, "T"), (86400, "H"), (7 * 86400, "D"), (28 * 86400, "W"),
                        (90 * 86400, "M"), (365 * 86400, "Q")]:
        if seconds < limit:
            return freq
    return "Y"


def dataset_patch_size(name):
    """The fixed patch size for a ts_data dataset (from its time step if it is not in DATASET_FREQ)."""
    if name not in DATASET_FREQ:
        from ts_data import load
        DATASET_FREQ[name] = freq_of_step(load(name)[1])
    return PATCH_SIZE[DATASET_FREQ[name]]


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"   # uni2ts is not tested on MPS


class MoiraiForecaster:
    """Salesforce/moirai-1.0-R-* and moirai-1.1-R-* (encoder-only, masked future patches, mixture output)."""

    def __init__(self, name="Salesforce/moirai-1.1-R-small", device=None, batch_size=256, patch_size=32,
                 num_samples=200, seed=0):
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        self.device = device or _device()
        module = MoiraiModule.from_pretrained(name).to(self.device).eval()
        self.model = MoiraiForecast(module=module, prediction_length=64, context_length=128, patch_size=patch_size,
                                    num_samples=num_samples, target_dim=1, feat_dynamic_real_dim=0,
                                    past_feat_dynamic_real_dim=0).to(self.device).eval()
        self.batch_size, self.patch_size, self.num_samples, self.seed = batch_size, patch_size, num_samples, seed
        self._params = None
        module.param_proj.register_forward_hook(self._keep_params)

    def _keep_params(self, _module, _inputs, output):
        self._params = output                       # pytree of (B, tokens, max_patch[, components]) tensors

    def set_dataset(self, name):
        self.patch_size = dataset_patch_size(name)

    def max_context(self, horizon):
        p = self.patch_size
        return (self.model.module.max_seq_len - math.ceil(horizon / p)) * p

    def predict(self, contexts, horizon=64, force=None):
        if force is not None and not np.isnan(np.asarray(force, dtype=np.float64)).all():
            raise ValueError("Moirai: forced (shared) normalization is not supported")
        return self.forecast(contexts, horizon)[0]

    def loglik(self, contexts, futures, horizon=64):
        return self.forecast(contexts, horizon, futures)[1]

    @torch.no_grad()
    def forecast(self, contexts, horizon=64, futures=None):
        """Quantiles (one (9, horizon) array per context) and, if futures are given, log p(y_t) for each step of
        each future (one (len(future),) array per context; futures longer than horizon are cut)."""
        p = self.patch_size
        n_tok = math.ceil(horizon / p)
        limit = self.max_context(horizon)
        contexts = [np.asarray(c, dtype=np.float32)[-limit:] for c in contexts]
        order = sorted(range(len(contexts)), key=lambda i: len(contexts[i]))
        quantiles, logliks = [None] * len(contexts), [None] * len(contexts)
        levels = torch.tensor(LEVELS, dtype=torch.float32)
        distr_output = self.model.module.distr_output
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            width = -(-max(len(contexts[i]) for i in idx) // p) * p
            target = np.zeros((len(idx), width), np.float32)
            observed = np.zeros((len(idx), width), bool)
            is_pad = np.ones((len(idx), width), bool)
            for r, i in enumerate(idx):
                c = contexts[i]
                target[r, width - len(c):] = np.nan_to_num(c, nan=0.0)
                observed[r, width - len(c):] = ~np.isnan(c)
                is_pad[r, width - len(c):] = False
            with self.model.hparams_context(prediction_length=horizon, context_length=width, patch_size=p):
                distr = self.model._get_distr(p, torch.tensor(target, device=self.device)[..., None],
                                              torch.tensor(observed, device=self.device)[..., None],
                                              torch.tensor(is_pad, device=self.device))
            # the future tokens are the last n_tok tokens; of each token's max_patch outputs only the first p count
            # (0-d entries: constants that uni2ts adds to the dict, e.g. the fixed normal scale)
            params = torch.utils._pytree.tree_map(lambda t: t[:, -n_tok:, :p].float() if t.ndim else t, self._params)
            d = distr_output.distribution(params, loc=distr.loc[:, -n_tok:].float(), scale=distr.scale[:, -n_tok:].float())
            with torch.random.fork_rng(devices=[self.device] if str(self.device).startswith("cuda") else []):
                torch.manual_seed(self.seed + b)            # one seed per batch (batches are fixed by the sorted order)
                s = d.sample(torch.Size((self.num_samples,))).reshape(self.num_samples, len(idx), -1)[..., :horizon]
                q = torch.quantile(s, levels.to(s.device), dim=0).cpu().numpy().astype(np.float32)   # (9, B, horizon)
                if futures is not None:
                    full = torch.zeros(len(idx), n_tok * p, device=s.device)
                    lens = []
                    for r, i in enumerate(idx):
                        y = np.asarray(futures[i], dtype=np.float32)[:horizon]
                        full[r, :len(y)] = torch.from_numpy(y).to(s.device)
                        lens.append(len(y))
                    lp = d.log_prob(full.reshape(len(idx), n_tok, p)).reshape(len(idx), -1).cpu().numpy()
            for r, i in enumerate(idx):
                quantiles[i] = q[:, r]
                if futures is not None:
                    logliks[i] = lp[r, :lens[r]].astype(np.float32)
        return quantiles, (logliks if futures is not None else None)
