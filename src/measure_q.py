"""CoDeC on quantile models as a GPU job: per-step quantile losses of every target's future, with and without context.

The quantile-model counterpart of measure_ts.py (docs/quantile-plan.md). For each model, target seed and dataset:
the same targets as on Chronos-T5 (ts_data.select_targets), scored once without context (condition "none") and,
for every run, under each condition of the config:

  prefix   kind "pre_same" | "pre_noise" | "pre_shuffled" | "pre_other", "length" values glued in front of the own
           history (measure_ts.make_pieces: the same contexts as on Chronos-T5); "scaling": "shared" (Chronos-2: the
           row is normalized with the target's own-history mean/std), "native" (the model normalizes the row itself)
           or "matched" (each piece affinely mapped to the own history's mean/std, then native normalization)
  group    (Chronos-2 only) kind "grp_same" | "grp_other" | "grp_noise" | "grp_shuffled", "k" rows of other windows in
           the target's group, "form" "past" (whole windows as past-only rows, the default) | "hist" | "cov"
           (see group_rows)
  fixed    kind "pre_fixed", "source" "usgs" | "london" | "synth", "length": a fixed prefix (src/prefixes.py), the
           same for every target and dataset; run k uses fixed prefix k (ReCaLL / Con-ReCall, docs/prefix-mia-plan.md)
  jitter   kind "jitter", "sigma": Gaussian noise (sigma x the history's std) added to the own history; Chronos-2 keeps
           the clean history's normalization (as on Chronos-T5)

Saved per row ("compute once, score many times"): qloss (per step, all levels of the model), qloss13 (per step, the
13 levels every Chronos-2 variant has; empty for TimesFM), qloss9 (per step, levels 0.1-0.9: comparable across models),
width80 (mean (q0.9 - q0.1) / s), the raw quantiles divided by s (float16, levels x steps; the 13 levels shared by
all Chronos-2 variants, TimesFM's 9; for the no-context row and runs 0-1 only, to keep files small), the target row's
normalization (norm_loc, norm_scale: forced or the model's own over the whole row), the share of prefix values more
than 5 own-history standard deviations from the own mean (prefix_z5), and the own history's std (own_std; 1e-5 =
flat history, where shared scaling degenerates).

    CONFIG=jobs/q1_sweep.json uv run python src/measure_q.py

Output, in the config's "out" folder:
    config.json                                       the settings; a rerun with different settings stops
    <model>/seed<s>/targets/<dataset>.parquet         which series and positions were chosen
    <model>/seed<s>/qloss/<dataset>.parquet           one row per (target, run, condition)
    run-<time>.json                                   the run record
Resumable: an existing dataset file is skipped.
"""

import hashlib
import json
import os
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from codec_q import (HORIZON, LEVELS9, LEVELS13, Row, Task, TimesFMScorer, chronos2_levels, context_order, level_index, load_chronos2,
                     native_loc_scale, own_scale, predict_chronos2, scaled_qloss)
from measure_ts import check_same_settings, make_pieces, targets_table, write_parquet
from run_record import REPO_ROOT, RunRecord
from prefixes import SOURCES, base_name, fixed_pieces, is_surrogate, match_piece, prefixes_table, surrogate_targets
from models_extra import FORECASTERS as EXTRA_FORECASTERS, load as load_extra_model
from ta_models import FORECASTERS as TA_FORECASTERS, load as load_ta_model
from ts_data import ALL_DATASETS, CATALOGUE, download, load, select_targets


def read_config():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    if "OUT" in os.environ:   # for local tests
        config["out"] = os.environ["OUT"]
    config.setdefault("datasets", list(CATALOGUE))
    return config


def model_tag(name):
    """Folder name for a model: the repo name, or for a checkpoint path its last two parts (group_a_step-1000)."""
    p = Path(str(name))
    return p.name if not p.exists() else f"{p.parent.parent.name}_{p.name}"


# ---------------------------------------------------------------- conditions

def group_order(tg, i, run, seed):
    """The same order of other targets as measure_ts.make_pieces (never the target's own series)."""
    order = context_order(len(tg), i, run) if seed == 0 else np.random.default_rng([seed, run, i]).permutation(len(tg))
    return [j for j in order if tg.pool_index[j] != tg.pool_index[i]]


def group_rows(cond, name, tg, i, run, seed, other_tg):
    """The k context rows of a group condition.

    kind: grp_same (other windows of the dataset), grp_other (windows of the paired dataset), grp_noise (Gaussian
    noise with each same-dataset window's mean and std), grp_shuffled (same-dataset windows shuffled in time).
    form: "past" (default) = the whole window (history + future, up to 192 values) as a past-only row ending where
    the target's history ends (complete examples before the target; Chronos-2's cross-learning mode);
    "hist" = the window's history only (128 values); "cov" = history as past and future as known future covariates
    (read by group attention as concurrent with the target's future).
    """
    kind, form, k = cond["kind"], cond.get("form", "past"), cond["k"]
    if kind == "grp_other":
        order = np.random.default_rng([seed, run, i, 11]).permutation(len(other_tg))[:k]
        src = other_tg
    else:
        order, src = group_order(tg, i, run, seed)[:k], tg
    rng = np.random.default_rng([list(ALL_DATASETS).index(base_name(name)), i, run, seed, 23])
    rows = []
    for j in order:
        hist, fut = src.history[j].copy(), src.future[j].copy()
        if kind == "grp_noise":
            w = np.concatenate([hist, fut])
            mu, sd = np.nanmean(w), np.nanstd(w) + 1e-6
            hist = rng.normal(mu, sd, len(hist)).astype(np.float32)
            fut = rng.normal(mu, sd, len(fut)).astype(np.float32)
        elif kind == "grp_shuffled":
            w = rng.permutation(np.concatenate([hist, fut]))
            hist, fut = w[: len(hist)], w[len(hist):]
        if form == "past":
            rows.append(Row(np.concatenate([hist, fut])))
        elif form == "hist":
            rows.append(Row(hist))
        elif form == "cov":
            rows.append(Row(hist, fut))
        else:
            raise ValueError(form)
    return rows


QUANTILE_RUNS = 2   # raw quantiles are stored for the no-context row and runs 0..QUANTILE_RUNS-1 (size)

PREFIX_KIND = {"pre_same": "same", "pre_noise": "noise", "pre_shuffled": "shuffled", "pre_other": "other"}


def condition_input(cond, name, tg, i, run, seed, other_tg, is_chronos2):
    """What the model gets for target i under a condition: a Task (Chronos-2) or a context array (TimesFM), and a
    dict of row facts (amount of context, the target row's normalization, extreme prefix values)."""
    h = tg.history[i]
    own = native_loc_scale(h)
    kind = cond["kind"]
    if kind in PREFIX_KIND or kind == "pre_fixed":
        scaling = cond.get("scaling", "shared")
        if kind == "pre_fixed":
            pieces = fixed_pieces(cond["source"], run, cond["length"])
        else:
            pieces = make_pieces(PREFIX_KIND[kind], name, tg, i, run, seed, cond["length"], None, other_tg)
        if scaling == "matched":
            pieces = [match_piece(p, *own) for p in pieces]
        prefix = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, np.float32)
        values = np.concatenate([prefix, h])
        z = np.abs((prefix - own[0]) / own[1])
        facts = dict(n_context=len(prefix), prefix_z5=float(np.nanmean(z > 5)) if len(prefix) else 0.0)
        if is_chronos2 and scaling == "shared":
            facts.update(norm_loc=own[0], norm_scale=own[1])
            return Task([Row(values, force=own)]), facts
        loc, scale = native_loc_scale(values)
        facts.update(norm_loc=loc, norm_scale=scale)
        return (Task([Row(values)]) if is_chronos2 else values), facts
    if kind == "jitter":
        rng = np.random.default_rng([list(ALL_DATASETS).index(base_name(name)), i, run, seed, int(cond["sigma"] * 1000)])
        noisy = (h + rng.normal(0, cond["sigma"] * (np.nanstd(h) + 1e-6), len(h))).astype(np.float32)
        facts = dict(n_context=0, prefix_z5=0.0, norm_loc=own[0], norm_scale=own[1])
        return (Task([Row(noisy, force=own)]) if is_chronos2 else noisy), facts
    if kind.startswith("grp_"):
        if not is_chronos2:
            raise ValueError(f"{kind}: group conditions need Chronos-2")
        rows = group_rows(cond, name, tg, i, run, seed, other_tg)
        return Task([Row(h)] + rows), dict(n_context=len(rows), prefix_z5=0.0, norm_loc=own[0], norm_scale=own[1])
    raise ValueError(kind)


def dataset_inputs(name, tg, conditions, runs, seed, other_tg, is_chronos2):
    rows, inputs = [], []
    for i in range(len(tg)):
        own = native_loc_scale(tg.history[i])
        rows.append(dict(target=i, run=-1, condition="none", n_context=0, prefix_z5=0.0, norm_loc=own[0],
                         norm_scale=own[1]))
        inputs.append(Task([Row(tg.history[i])]) if is_chronos2 else tg.history[i])
        for run in range(runs):
            for cond in conditions:
                x, facts = condition_input(cond, name, tg, i, run, seed, other_tg, is_chronos2)
                rows.append(dict(target=i, run=run, condition=cond["name"], **facts))
                inputs.append(x)
    return rows, inputs


def qloss_table(name, tg, rows, quantiles, levels):
    idx9 = level_index(levels, LEVELS9)
    idx13 = level_index(levels, LEVELS13)
    i10, i90 = level_index(levels, [0.1, 0.9])
    q_all, q13, q9, width, stored = [], [], [], [], []
    for r, q in zip(rows, quantiles):
        i = r["target"]
        y, s = tg.future[i], own_scale(tg.history[i])
        k = len(y)
        q_all.append(scaled_qloss(q, y, levels, s).tolist())
        q13.append(scaled_qloss(q[idx13], y, LEVELS13, s).tolist() if idx13 is not None else [])
        q9.append(scaled_qloss(q[idx9], y, LEVELS9, s).tolist())
        width.append(float(np.mean(q[i90, :k] - q[i10, :k]) / s))
        keep = idx13 if idx13 is not None else slice(None)          # Chronos-2 family: the 13 shared levels
        stored.append((q[keep, :k] / s).astype(np.float16).ravel() if r["run"] <= QUANTILE_RUNS - 1
                      else np.zeros(0, np.float16))
    cols = {"dataset": [name] * len(rows)}
    for key in ["target", "run", "condition", "n_context"]:
        cols[key] = [r[key] for r in rows]
    for key in ["prefix_z5", "norm_loc", "norm_scale"]:
        cols[key] = pa.array([r[key] for r in rows], type=pa.float32())
    cols["own_std"] = pa.array([native_loc_scale(tg.history[r["target"]])[1] for r in rows], type=pa.float32())
    cols["qloss"] = pa.array(q_all, type=pa.list_(pa.float32()))
    cols["qloss13"] = pa.array(q13, type=pa.list_(pa.float32()))
    cols["qloss9"] = pa.array(q9, type=pa.list_(pa.float32()))
    cols["width80"] = pa.array(width, type=pa.float32())
    cols["quantiles"] = pa.array(stored, type=pa.list_(pa.float16()))
    return pa.table(cols)


# ---------------------------------------------------------------- main

def main():
    config = read_config()
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    conditions, datasets = config["conditions"], config["datasets"]
    other_of = dict(zip(datasets, datasets[1:] + datasets[:1]))   # as in measure_ts: the next dataset in the list

    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in dict.fromkeys(base_name(n) for n in datasets):
            record.add_data(name, download(name))
        fixed = sorted({c["source"] for c in conditions if c["kind"] == "pre_fixed"})
        for src in fixed:
            if src in SOURCES:
                record.add_data(SOURCES[src], download(SOURCES[src]))
        if fixed:
            write_parquet(prefixes_table(fixed, config["runs"]), out / "prefixes.parquet")
        written, skipped, inputs_done, seconds = 0, 0, 0, 0.0
        for model_name in config["models"]:
            tag = model_tag(model_name)
            is_moirai = "moirai" in str(model_name).lower()     # Moirai-1.x: only in envs/uni2ts
            is_extra = any(k in str(model_name).lower() for k in EXTRA_FORECASTERS)   # Toto-2.0, TiRex-2 (before TiRex-1)
            generic = is_moirai or is_extra or any(k in str(model_name).lower() for k in TA_FORECASTERS)
            is_chronos2 = not generic and "timesfm" not in str(model_name).lower()
            if all((out / tag / f"seed{s}" / "qloss" / f"{n}.parquet").exists()
                   for s in config["target_seeds"] for n in datasets):
                skipped += len(datasets) * len(config["target_seeds"])
                continue
            if is_chronos2:
                model = load_chronos2(model_name)
                levels = chronos2_levels(model)
                predict = lambda xs: predict_chronos2(model, xs, max_rows=config["max_rows"])
                print(f"{model_name} on {model.device}", flush=True)
            elif is_moirai:
                from moirai_forecast import MoiraiForecaster
                scorer = MoiraiForecaster(model_name, batch_size=config["batch_size"],
                                          num_samples=config.get("num_samples", 200), seed=config.get("sample_seed", 0))
                levels = LEVELS9
                record.note("uni2ts_env", {"uni2ts": metadata.version("uni2ts"), "uv_lock_sha256": hashlib.sha256(
                    (REPO_ROOT / "envs/uni2ts/uv.lock").read_bytes()).hexdigest()})
                print(f"{model_name} (Moirai)", flush=True)
            elif is_extra:
                scorer = load_extra_model(model_name, batch_size=config["batch_size"])
                levels = LEVELS9
                predict = lambda xs: scorer.predict(xs, HORIZON)
                print(f"{model_name} (models_extra)", flush=True)
            elif generic:
                scorer = load_ta_model(model_name, batch_size=config["batch_size"])
                levels = LEVELS9
                predict = lambda xs: scorer.predict(xs, HORIZON)
                print(f"{model_name} (ta_models)", flush=True)
            else:
                scorer = TimesFMScorer(model_name, max_context=config.get("max_context", 1152),
                                       batch_size=config["batch_size"])
                levels = scorer.levels
                predict = scorer.predict
                print(f"{model_name} (TimesFM)", flush=True)
            record.add_data(f"model:{tag}", str(model_name))
            record.note(f"levels:{tag}", [float(x) for x in levels])
            for seed in config["target_seeds"]:
                base = out / tag / f"seed{seed}"
                cache = {}

                def targets_for(name):
                    if name not in cache:
                        base_ds = base_name(name)
                        tg = select_targets(base_ds, load(base_ds)[0], n=config["n_targets"], seed=seed)
                        cache[name] = surrogate_targets(tg, name, seed) if is_surrogate(name) else tg
                    return cache[name]

                for name in datasets:
                    path = base / "qloss" / f"{name}.parquet"
                    if path.exists():
                        skipped += 1
                        continue
                    tg = targets_for(name)
                    if len(tg) == 0:
                        print(f"  {name}: no targets", flush=True)
                        continue
                    needs_other = any(c["kind"] in ("pre_other", "grp_other") for c in conditions)
                    other_tg = targets_for(other_of[name]) if needs_other else None
                    rows, inputs = dataset_inputs(name, tg, conditions, config["runs"], seed, other_tg, is_chronos2)
                    t0 = time.time()
                    if is_moirai:   # patch size fixed per dataset; quantiles and exact log-likelihood in one pass
                        scorer.set_dataset(base_name(name))
                        record.note(f"patch_size:{tag}:{name}", scorer.patch_size)
                        quantiles, loglik = scorer.forecast(inputs, HORIZON, [tg.future[r["target"]] for r in rows])
                    else:
                        quantiles, loglik = predict(inputs), None
                    seconds += time.time() - t0
                    inputs_done += len(inputs)
                    write_parquet(targets_table(tg, values=is_surrogate(name)), base / "targets" / f"{name}.parquet")
                    table = qloss_table(name, tg, rows, quantiles, levels)
                    if loglik is not None:   # per future step, log p(y_t) in original units
                        table = table.append_column("loglik", pa.array([x.tolist() for x in loglik],
                                                                       type=pa.list_(pa.float32())))
                    write_parquet(table, path)
                    written += 1
                    print(f"  {tag} seed{seed} {name:24s} {len(inputs):6d} inputs, "
                          f"{inputs_done / max(seconds, 1e-9):,.0f} inputs/s so far", flush=True)
            if is_chronos2:
                del model
            else:
                del scorer
            if torch.cuda.is_available():
                record.note(f"peak_gpu_memory_gib:{tag}", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        record.note("files_written", written)
        record.note("files_skipped", skipped)
        record.note("inputs", inputs_done)
        record.note("inputs_per_s", round(inputs_done / seconds, 1) if seconds else None)
    print(f"done: {written} files written, {skipped} already there")


if __name__ == "__main__":
    main()
