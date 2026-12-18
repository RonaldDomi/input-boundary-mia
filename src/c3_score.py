"""Attack battery for the Chronos-3 membership study (docs/c3-plan.md), written 2026-12-18 before any result.

Reads window tables (src/c3_windows.py) and scores every window with every model, from the RAW model forward (never
Chronos3Pipeline.predict: its cross-series batching, context upsampling, symmetric averaging, integer snapping and
clipping change the input or the forecast). float32, every window its own group.

Common unit: each model's raw quantiles and the true future are mapped through
    n(v) = arcsinh((v - loc) / scale),   loc, scale = mean and std of the window's observed input values
(Chronos-3's InstanceNorm rule: a constant input gets loc = its value, scale = 1e-5). For Chronos-2 and Chronos-3 this
is the model's own training unit; for Bolt it is a shared unit, not its native one.

Tier 1, one forward per window and model (all free readouts), stored per window:
  loss_own   native quantile loss: mean over steps of sum over the model's levels of 2|y - q| |1{y <= q} - tau|
  step13     per-step loss on the 13 levels of Chronos-2-Synth (0.01, 0.05, 0.1..0.9, 0.95, 0.99), NaN if the model
             lacks them (Bolt); step9: per-step loss on 0.1..0.9 (all models)
  logd       per-step log-density of the truth, from a piecewise-linear CDF through the model's quantile knots with
             exponential tails holding the outer mass (Gasthaus 2019); knot gaps floored at 1e-6
  pit        per-step CDF value of the truth (same construction); z: per-step (log f(y) - mu) / sigma over the
             forecast's own segments (Min-K%++ analogue)
  sharp80, cover80, iscore80   mean width of [q0.1, q0.9], share of steps inside it, interval score (alpha 0.2)
  inst_rank  share of 20 distractor futures (other windows of the same contrast, dataset, side and size, each in its
             own normalised unit) with a lower step9 loss under this window's forecast than the true future
Tier 2, for the models and windows chosen in the config (a balanced subset per contrast):
  edit       loss9 change of the true future after one input value (position L - H/2) moves by -2, -1, -0.5, +0.5,
             +1, +2 input standard deviations (neighbour attack on the input; the forecast reads only the input)
  ctx        loss9 change when the input of another window (same contrast, dataset and side) is added as a second row
             of the same group, 5 draws (CoDeC / ReCaLL analogue through group attention)
  roll       Chronos-2/3 only: the future forecast patch by patch, each step's median appended to the input; drift =
             mean |n(rolled median) - n(y)| minus the same for the direct median (Lapacz & Pawlak 2026 analogue)

    CONFIG=jobs/c3_score.json uv run python src/c3_score.py
Output: <out>/<model tag>/<contrast>.parquet (tier 1) and <contrast>_t2.parquet (tier 2), run-*.json. Resumable.
"""

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from run_record import RunRecord

LV13 = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
LV9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
EDITS = [-2, -1, -0.5, 0.5, 1, 2]


# ---------------------------------------------------------------- models
class Model:
    def __init__(self, spec, device):
        from chronos import Chronos2Pipeline, Chronos3Pipeline, ChronosBoltPipeline
        cls = {"c3": Chronos3Pipeline, "c2": Chronos2Pipeline, "bolt": ChronosBoltPipeline}[spec["kind"]]
        self.kind, self.tag = spec["kind"], spec["tag"]
        self.pipe = cls.from_pretrained(spec["name"], device_map=device, dtype=torch.float32)
        self.model = self.pipe.model.eval()
        self.levels = np.asarray([float(q) for q in self.pipe.quantiles])
        self.patch = getattr(self.model.chronos_config, "output_patch_size", 64) if self.kind != "bolt" else 64

    @torch.no_grad()
    def forecast(self, past, H, group_ids=None):
        """Raw quantiles (B, Q, H) as numpy, for a (B, L) float32 tensor of inputs (NaN = missing)."""
        x = past.to(self.model.device)
        if self.kind == "bolt":
            q = self.model(context=x).quantile_preds
        else:
            kw = dict(context=x, num_output_patches=int(np.ceil(H / self.patch)))
            if group_ids is not None:
                kw["group_ids"] = group_ids.to(self.model.device)
            q = self.model(**kw).quantile_preds
        return q[..., :H].float().cpu().numpy()


# ---------------------------------------------------------------- scores in the common unit
def loc_scale(past):
    """Chronos-3's InstanceNorm on each row of past (B, L) numpy: mean, std; constant rows: loc = value, scale 1e-5."""
    loc = np.nan_to_num(np.nanmean(past, axis=1), nan=0.0)
    scale = np.nan_to_num(np.sqrt(np.nanmean((past - loc[:, None]) ** 2, axis=1)), nan=1.0)
    hi, lo = np.nanmax(past, axis=1), np.nanmin(past, axis=1)
    const = hi == lo
    loc = np.where(const, hi, loc)
    scale = np.where(const | (scale == 0), 1e-5, scale)
    return loc[:, None], scale[:, None]


def norm(v, loc, scale):
    """n(v) for v (B, ..., H) with loc, scale (B, 1)."""
    shape = (-1,) + (1,) * (v.ndim - 1)
    return np.arcsinh((v - loc.reshape(shape)) / scale.reshape(shape))


def pinball(y, q, levels):
    """Per-step quantile loss summed over levels: y (B, H), q (B, Q, H) -> (B, H)."""
    t = levels[None, :, None]
    return (2 * np.abs((y[:, None, :] - q) * ((y[:, None, :] <= q).astype(np.float64) - t))).sum(1)


def subset(levels, want):
    idx = [int(np.argmin(np.abs(levels - w))) for w in want]
    return idx if all(abs(levels[i] - w) < 1e-6 for i, w in zip(idx, want)) else None


def density_stats(y, q, levels):
    """Per-step log-density, PIT and Min-K%++ z of y under the piecewise-linear CDF through the knots (B, Q, H)."""
    B, Q, H = q.shape
    dq = np.maximum(np.diff(q, axis=1), 1e-6)                        # (B, Q-1, H)
    dtau = np.diff(levels)[None, :, None]
    dens = dtau / dq                                                 # segment densities
    lo_rate = dens[:, 0] / levels[0]; hi_rate = dens[:, -1] / (1 - levels[-1])
    logf = np.empty((B, H)); pit = np.empty((B, H))
    below, above = y < q[:, 0], y > q[:, -1]
    k = np.clip((y[:, None, :] >= q).sum(1) - 1, 0, Q - 2)           # segment index
    dk = np.take_along_axis(dens, k[:, None, :], 1)[:, 0]
    qk = np.take_along_axis(q, k[:, None, :], 1)[:, 0]
    tk = levels[k]
    logf[:] = np.log(dk); pit[:] = tk + (y - qk) * dk
    lb = np.log(levels[0] * lo_rate) - lo_rate * (q[:, 0] - y)
    ub = np.log((1 - levels[-1]) * hi_rate) - hi_rate * (y - q[:, -1])
    logf = np.where(below, lb, np.where(above, ub, logf))
    pit = np.where(below, levels[0] * np.exp(-lo_rate * (q[:, 0] - y)),
                   np.where(above, 1 - (1 - levels[-1]) * np.exp(-hi_rate * (y - q[:, -1])), pit))
    w = dtau / dtau.sum()
    ld = np.log(dens)
    mu = (w * ld).sum(1); sd = np.sqrt((w * (ld - mu[:, None, :]) ** 2).sum(1)) + 1e-9
    return logf, np.clip(pit, 0, 1), (logf - mu) / sd


def tier1(model, W, H, distract):
    """All tier-1 readouts for windows W (DataFrame rows with past, future of one size)."""
    past = np.stack(W.past.map(np.asarray)).astype(np.float32)
    fut = np.stack(W.future.map(np.asarray)).astype(np.float64)
    loc, scale = loc_scale(past.astype(np.float64))
    q = model.forecast(torch.tensor(past), H).astype(np.float64)
    qn, yn = norm(q, loc, scale), norm(fut, loc, scale)
    lv = model.levels
    out = {"loss_own": pinball(yn, qn, lv).mean(1)}
    i13, i9 = subset(lv, LV13), subset(lv, LV9)
    out["step13"] = list(pinball(yn, qn[:, i13], lv[i13]).astype(np.float32)) if i13 else [np.full(H, np.nan, np.float32)] * len(W)
    s9 = pinball(yn, qn[:, i9], lv[i9])
    out["step9"] = list(s9.astype(np.float32))
    logf, pit, z = density_stats(yn, qn, lv)
    out["logd"], out["pit"], out["z"] = list(logf.astype(np.float32)), list(pit.astype(np.float32)), list(z.astype(np.float32))
    a, b = subset(lv, [0.1])[0], subset(lv, [0.9])[0]
    lo_, hi_ = qn[:, a], qn[:, b]
    out["sharp80"] = (hi_ - lo_).mean(1)
    out["cover80"] = ((yn >= lo_) & (yn <= hi_)).mean(1)
    out["iscore80"] = ((hi_ - lo_) + 10 * (lo_ - yn) * (yn < lo_) + 10 * (yn - hi_) * (yn > hi_)).mean(1)
    # instance rank: distractor futures, each normalised by its own input, scored under this window's forecast
    true9 = s9.mean(1); ranks = []
    for r in range(len(W)):
        d = distract[r]
        if len(d) == 0:
            ranks.append(np.nan); continue
        dl = pinball(d, np.repeat(qn[r:r + 1][:, i9], len(d), 0), lv[i9]).mean(1)
        ranks.append(float((dl < true9[r]).mean()))
    out["inst_rank"] = np.asarray(ranks)
    return out, q


def tier2(model, W, H, pool, rng_key):
    past = np.stack(W.past.map(np.asarray)).astype(np.float32)
    fut = np.stack(W.future.map(np.asarray)).astype(np.float64)
    loc, scale = loc_scale(past.astype(np.float64))
    yn = norm(fut, loc, scale)
    i9 = subset(model.levels, LV9); lv9 = model.levels[i9]
    loss = lambda q: pinball(yn, norm(q.astype(np.float64), loc, scale)[:, i9], lv9).mean(1)
    base = loss(model.forecast(torch.tensor(past), H))
    L = past.shape[1]; pos = L - H // 2
    sd = np.nanstd(past, axis=1)
    edit = []
    for a in EDITS:
        p2 = past.copy(); p2[:, pos] = p2[:, pos] + a * sd
        edit.append(loss(model.forecast(torch.tensor(p2), H)) - base)
    out = {"base9": base, "edit": list(np.stack(edit, 1).astype(np.float32))}
    if model.kind != "bolt":
        ctx = []
        for d in range(5):
            others = np.stack([pool[r][d] for r in range(len(W))]).astype(np.float32)
            both = np.empty((2 * len(W), L), np.float32); both[0::2] = past; both[1::2] = others
            gid = torch.arange(len(W)).repeat_interleave(2)
            q = model.forecast(torch.tensor(both), H, group_ids=gid)[0::2]
            ctx.append(loss(q) - base)
        out["ctx"] = list(np.stack(ctx, 1).astype(np.float32))
        roll = past.copy(); med = []
        mi = subset(model.levels, [0.5])[0]
        for s in range(0, H, model.patch):
            q = model.forecast(torch.tensor(roll), min(model.patch, H - s))
            m = q[:, mi]; med.append(m)
            roll = np.concatenate([roll[:, m.shape[1]:], m.astype(np.float32)], 1)
        rolled = np.concatenate(med, 1)[:, :H]
        direct = model.forecast(torch.tensor(past), H)[:, mi]
        out["roll"] = np.abs(norm(rolled, loc, scale) - yn).mean(1) - np.abs(norm(direct, loc, scale) - yn).mean(1)
    return out


# ---------------------------------------------------------------- driver
def as_table(W, out):
    cols = {"wid": W.index.to_numpy()}
    for k, v in out.items():
        if isinstance(v, list):
            cols[k] = pa.array([np.asarray(x, np.float32).tolist() for x in v], type=pa.list_(pa.float32()))
        else:
            cols[k] = pa.array(np.asarray(v, np.float64))
    return pa.table(cols)


def distractors(T, seed=0, n=20):
    """For each window: n distractor futures from other units of the same (dataset, side, L, H), each normalised by
    its own input."""
    past = np.stack(T.past.map(np.asarray)).astype(np.float64)
    fut = np.stack([np.asarray(f, np.float64) for f in T.future]) if T.H.nunique() == 1 else None
    out = [None] * len(T)
    for _, g in T.groupby(["dataset", "side", "L", "H"]):
        idx = g.index.to_numpy()
        P = np.stack(g.past.map(np.asarray)).astype(np.float64); F = np.stack(g.future.map(np.asarray)).astype(np.float64)
        lc, sc = loc_scale(P); Fn = norm(F, lc, sc)
        units = g.unit.to_numpy()
        for r, i in enumerate(idx):
            cand = np.flatnonzero(units != units[r])
            pick = np.random.default_rng([seed, int(i)]).choice(cand, size=min(n, len(cand)), replace=False) if len(cand) else []
            out[T.index.get_loc(i)] = Fn[pick]
    return out


def ctx_pool(T, seed=0, draws=5):
    """For each window: the inputs of `draws` other windows of the same (dataset, side, L), other units."""
    out = [None] * len(T)
    for _, g in T.groupby(["dataset", "side", "L"]):
        P = np.stack(g.past.map(np.asarray)).astype(np.float32); units = g.unit.to_numpy()
        for r, i in enumerate(g.index.to_numpy()):
            cand = np.flatnonzero(units != units[r])
            if not len(cand):
                cand = np.arange(len(g))
            pick = np.random.default_rng([seed, 7, int(i)]).choice(cand, size=draws, replace=len(cand) < draws)
            out[T.index.get_loc(i)] = P[pick]
    return out


def balanced_subset(T, cap, seed=0):
    """At most cap windows, half per side, units sampled evenly."""
    keep = []
    for side, g in T.groupby("side"):
        k = min(len(g), cap // 2)
        keep.append(g.sample(n=k, random_state=seed))
    return pd.concat(keep).sort_index()


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    with RunRecord(out, config) as record:
        tables = {}
        for p in config["windows"]:
            T = pq.read_table(p).to_pandas()
            if config.get("max_windows"):
                T = T.groupby(["dataset", "side"], group_keys=False).apply(
                    lambda g: g.sample(n=min(len(g), config["max_windows"]), random_state=0))
            tables[Path(p).stem] = T.reset_index(drop=True)
            record.add_data(Path(p).stem, p)
        for spec in config["models"]:
            model = None
            for name, T in tables.items():
                path = out / spec["tag"] / f"{name}.parquet"
                t2path = out / spec["tag"] / f"{name}_t2.parquet"
                want2 = spec["tag"] in config.get("tier2_models", [])
                if path.exists() and (t2path.exists() or not want2):
                    continue
                if model is None:
                    t0 = time.time(); model = Model(spec, device)
                    print(f"{spec['tag']} loaded ({time.time() - t0:.0f} s), {len(model.levels)} levels", flush=True)
                if not path.exists():
                    D = distractors(T)
                    parts, t0 = [], time.time()
                    for (L, H), g in T.groupby(["L", "H"]):
                        for s in range(0, len(g), config["batch_size"]):
                            b = g.iloc[s: s + config["batch_size"]]
                            o, _ = tier1(model, b, H, [D[T.index.get_loc(i)] for i in b.index])
                            parts.append(as_table(b, o))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(pa.concat_tables(parts), path)
                    print(f"  {spec['tag']} {name}: tier 1, {len(T)} windows, {len(T) / (time.time() - t0):.0f}/s", flush=True)
                if want2 and not t2path.exists():
                    S = balanced_subset(T, config.get("tier2_cap", 6000))
                    pool = ctx_pool(T)
                    parts, t0 = [], time.time()
                    for (L, H), g in S.groupby(["L", "H"]):
                        for s in range(0, len(g), config["batch_size"] // 2):
                            b = g.iloc[s: s + config["batch_size"] // 2]
                            o = tier2(model, b, H, [pool[T.index.get_loc(i)] for i in b.index], name)
                            parts.append(as_table(b, o))
                    pq.write_table(pa.concat_tables(parts), t2path)
                    print(f"  {spec['tag']} {name}: tier 2, {len(S)} windows, {len(S) / (time.time() - t0):.0f}/s", flush=True)
            if model is not None:
                del model
                if torch.cuda.is_available():
                    record.note(f"peak_gpu_memory_gib:{spec['tag']}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    print("done")


if __name__ == "__main__":
    main()
