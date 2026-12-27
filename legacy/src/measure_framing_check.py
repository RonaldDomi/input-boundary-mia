"""Framing-lock diagnostic check (2026-12-21) on existing G1 (Chronos-T5-small) and P1 (Chronos-3-mini) checkpoints.

Tests four hypotheses in ~4 minutes on 1 GPU, with zero new training:
  1. t5_alone_scale   Chronos-T5 target alone (no past) across 17 fine scale multipliers around the true training
                      history scale s_hist (0.95..1.05, down to +-0.03% steps) -> measures exact scale-key width.
  2. t5_oracle_shift  Chronos-T5 target WITH its own 512-step past:
                      (a) 9 scale multipliers (0.95..1.05) -> tests reference-free scale-shift attack;
                      (b) black-box left-trim of k in {1, 4, 16, 32} oldest past values with recomputed native scale.
  3. c3_framing       Chronos-3-mini on P1 windows:
                      (a) split_shift d in {0, 1, 2, 4, 8, 16}: feed past[:-d], forecast H+d, score same future[d:d+H]
                          -> tests off-phase (1,2,4,8) vs patch-aligned (16) shift & reference-free framing-shift attack;
                      (b) left_trim k in {1, 4, 16, 32}: feed past[k:] -> keeps patch phase aligned, nudges InstanceNorm.
  4. c3_clean_ctx     Chronos-3-mini group-attention CoDeC with STRICTLY clean (dose == 0) context pool for all doses,
                      removing the side-label leakage bug in src/c3_score.py.

    CONFIG=jobs/framing_check.json uv run python src/measure_framing_check.py
Output: <out>/{t5_alone_scale,t5_oracle_shift,c3_framing,c3_clean_ctx}.parquet, run-*.json. Resumable per probe.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import c3_score as C3
import measure_nohist as M
from codec_ts import future_logprobs, load_model, own_scale
from run_record import RunRecord
from ts_data import download

ALONE_MULTS = [0.95, 0.98, 0.99, 0.995, 0.997, 0.9985, 0.9993, 0.9997, 1.0,
               1.0003, 1.0007, 1.0015, 1.003, 1.005, 1.01, 1.02, 1.05]
ORACLE_MULTS = [0.95, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.05]
TRIMS = [1, 4, 16, 32]
SPLIT_SHIFTS = [0, 1, 2, 4, 8, 16]


def run_t5_probes(config, out, record):
    p_alone = out / "t5_alone_scale.parquet"
    p_oracle = out / "t5_oracle_shift.parquet"
    if p_alone.exists() and p_oracle.exists():
        print("T5 probes already exist; skipping", flush=True)
        return
    plan = pq.read_table(config["g1_plan"]).to_pandas()
    if config.get("max_targets"):
        plan = plan.groupby(["dataset", "dose"], group_keys=False).head(config["max_targets"]).reset_index(drop=True)
    datasets = sorted(plan.dataset.unique())
    for d in datasets:
        record.add_data(d, download(d))
    series = {d: M.trained_series(d) for d in datasets}

    # Pre-extract (past, future, s_hist, s_own) once in plan row order
    pasts, futures, s_hists, s_owns = [], [], [], []
    for r in plan.itertuples(index=False):
        y = series[r.dataset][r.pool_index]
        p = y[max(0, r.start - 512): r.start].astype(np.float32)
        f = y[r.start: r.start + 64].astype(np.float32)
        pasts.append(p); futures.append(f)
        s_hists.append(own_scale(p)); s_owns.append(own_scale(f))

    alone_rows, oracle_rows = [], []
    bs_alone = config.get("t5_batch_alone", 1024)
    bs_oracle = config.get("t5_batch_oracle", 256)

    for tag, model_name in config["t5_models"].items():
        tok, model = load_model(model_name)
        print(f"T5 loaded {tag} ({model_name}) on {model.device}", flush=True)

        if not p_alone.exists():
            t0 = time.time()
            pairs, meta = [], []
            for idx in range(len(plan)):
                f, sh = futures[idx], s_hists[idx]
                for m in ALONE_MULTS:
                    ids, mask, lab, *_ = M.encode(tok, None, None, f, sh * m, 512)
                    pairs.append(dict(ids=ids, mask=mask, labels=lab))
                    meta.append((idx, float(m)))
            lps = future_logprobs(model, pairs, batch_size=bs_alone)
            means = [float(np.mean(np.asarray(v)[1:])) for v in lps]
            for (idx, m), lp in zip(meta, means):
                alone_rows.append(dict(model=tag, row=idx, mult=m, lp=lp))
            print(f"  t5_alone_scale {tag}: {len(pairs)} windows in {time.time() - t0:.1f}s", flush=True)

        if not p_oracle.exists():
            t0 = time.time()
            pairs, meta = [], []
            for idx in range(len(plan)):
                p, f, sh = pasts[idx], futures[idx], s_hists[idx]
                for m in ORACLE_MULTS:
                    ids, mask, lab, *_ = M.encode(tok, None, p, f, sh * m, 512)
                    pairs.append(dict(ids=ids, mask=mask, labels=lab))
                    meta.append((idx, "scale", float(m)))
                for k in TRIMS:
                    pk = p[k:] if len(p) > k else p
                    ids, mask, lab, *_ = M.encode(tok, None, pk, f, own_scale(pk), 512)
                    pairs.append(dict(ids=ids, mask=mask, labels=lab))
                    meta.append((idx, "trim", float(k)))
            lps = future_logprobs(model, pairs, batch_size=bs_oracle)
            means = [float(np.mean(np.asarray(v)[1:])) for v in lps]
            for (idx, kind, val), lp in zip(meta, means):
                oracle_rows.append(dict(model=tag, row=idx, kind=kind, val=val, lp=lp))
            print(f"  t5_oracle_shift {tag}: {len(pairs)} windows in {time.time() - t0:.1f}s", flush=True)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_meta = plan[["dataset", "target", "pool_index", "start", "dose"]].copy()
    base_meta["row"] = np.arange(len(plan))
    base_meta["s_hist"] = s_hists
    base_meta["s_own"] = s_owns
    if not p_alone.exists():
        df = pd.DataFrame(alone_rows).merge(base_meta, on="row")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p_alone)
    if not p_oracle.exists():
        df = pd.DataFrame(oracle_rows).merge(base_meta, on="row")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p_oracle)


def clean_dose0_pool(W, seed=0, draws=5):
    """For each window in W: `draws` clean (dose == 0) context inputs from OTHER units of the same (dataset, L)."""
    out = [None] * len(W)
    n_clean_units = np.zeros(len(W), dtype=int)
    for _, g in W.groupby(["dataset", "L"]):
        P = np.stack(g.past.map(np.asarray)).astype(np.float32)
        units = g.unit.to_numpy()
        doses = g.dose.to_numpy()
        clean_mask = doses == 0
        for r, i in enumerate(g.index.to_numpy()):
            cand = np.flatnonzero(clean_mask & (units != units[r]))
            n_clean_units[W.index.get_loc(i)] = len(np.unique(units[cand])) if len(cand) else 0
            if not len(cand):
                out[W.index.get_loc(i)] = None
                continue
            pick = np.random.default_rng([seed, 7, int(i)]).choice(cand, size=draws, replace=len(cand) < draws)
            out[W.index.get_loc(i)] = P[pick]
    return out, n_clean_units


def run_c3_probes(config, out, record):
    p_frame = out / "c3_framing.parquet"
    p_ctx = out / "c3_clean_ctx.parquet"
    if p_frame.exists() and p_ctx.exists():
        print("C3 probes already exist; skipping", flush=True)
        return
    W = pq.read_table(config["c3_windows"]).to_pandas()
    if config.get("max_targets"):
        W = W.groupby(["dataset", "dose"], group_keys=False).head(config["max_targets"]).reset_index(drop=True)
    record.add_data("c3_windows", config["c3_windows"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = config.get("c3_batch_size", 256)
    draws = config.get("ctx_draws", 5)

    pool, n_clean_units = clean_dose0_pool(W, seed=0, draws=draws)
    frame_rows, ctx_rows = [], []

    for spec in config["c3_models"]:
        t0 = time.time()
        model = C3.Model(spec, device)
        lv = model.levels
        i13 = C3.subset(lv, C3.LV13)
        i9 = C3.subset(lv, C3.LV9)
        lv13, lv9 = lv[i13], lv[i9]
        print(f"C3 loaded {spec['tag']} ({time.time() - t0:.1f}s)", flush=True)

        # Compute base loss13 & loss9 once per window in original unit
        past_all = np.stack(W.past.map(np.asarray)).astype(np.float32)
        fut_all = np.stack(W.future.map(np.asarray)).astype(np.float64)
        H = int(W.H.iloc[0])
        loc_all, scale_all = C3.loc_scale(past_all.astype(np.float64))
        yn_all = C3.norm(fut_all, loc_all, scale_all)

        def score_batch(inp_np, pred_H, slc=slice(None)):
            l13_list, l9_list = [], []
            for s in range(0, len(inp_np), bs):
                e = min(len(inp_np), s + bs)
                q = model.forecast(torch.tensor(inp_np[s:e]), pred_H).astype(np.float64)[:, :, slc]
                qn = C3.norm(q, loc_all[s:e], scale_all[s:e])
                l13_list.append(C3.pinball(yn_all[s:e], qn[:, i13], lv13).mean(1))
                l9_list.append(C3.pinball(yn_all[s:e], qn[:, i9], lv9).mean(1))
            return np.concatenate(l13_list), np.concatenate(l9_list)

        if not p_frame.exists():
            t0 = time.time()
            for d in SPLIT_SHIFTS:
                inp = past_all if d == 0 else past_all[:, :-d]
                l13, l9 = score_batch(inp, H + d, slice(d, d + H))
                for idx in range(len(W)):
                    frame_rows.append(dict(model=spec["tag"], wid=idx, kind="split_shift", val=int(d),
                                           loss13=float(l13[idx]), loss9=float(l9[idx])))
            for k in TRIMS:
                inp = past_all[:, k:]
                l13, l9 = score_batch(inp, H, slice(0, H))
                for idx in range(len(W)):
                    frame_rows.append(dict(model=spec["tag"], wid=idx, kind="left_trim", val=int(k),
                                           loss13=float(l13[idx]), loss9=float(l9[idx])))
            print(f"  c3_framing {spec['tag']}: {len(SPLIT_SHIFTS) + len(TRIMS)} conditions in {time.time() - t0:.1f}s", flush=True)

        if not p_ctx.exists():
            t0 = time.time()
            base13, base9 = score_batch(past_all, H, slice(0, H))
            valid = [i for i in range(len(W)) if pool[i] is not None]
            d13 = np.full((len(W), draws), np.nan, dtype=np.float64)
            d9 = np.full((len(W), draws), np.nan, dtype=np.float64)
            bs2 = max(1, bs // 2)
            for dr in range(draws):
                for s in range(0, len(valid), bs2):
                    idxs = valid[s: s + bs2]
                    p_sub = past_all[idxs]
                    o_sub = np.stack([pool[i][dr] for i in idxs]).astype(np.float32)
                    both = np.empty((2 * len(idxs), p_sub.shape[1]), np.float32)
                    both[0::2] = p_sub; both[1::2] = o_sub
                    gid = torch.arange(len(idxs)).repeat_interleave(2)
                    q = model.forecast(torch.tensor(both), H, group_ids=gid)[0::2].astype(np.float64)
                    qn = C3.norm(q, loc_all[idxs], scale_all[idxs])
                    l13 = C3.pinball(yn_all[idxs], qn[:, i13], lv13).mean(1)
                    l9 = C3.pinball(yn_all[idxs], qn[:, i9], lv9).mean(1)
                    d13[idxs, dr] = l13 - base13[idxs]
                    d9[idxs, dr] = l9 - base9[idxs]
            for idx in range(len(W)):
                ctx_rows.append(dict(model=spec["tag"], wid=idx, base13=float(base13[idx]), base9=float(base9[idx]),
                                     ctx13=float(np.nanmean(d13[idx])), ctx9=float(np.nanmean(d9[idx])),
                                     n_clean_units=int(n_clean_units[idx])))
            print(f"  c3_clean_ctx {spec['tag']}: {len(valid)} windows x {draws} draws in {time.time() - t0:.1f}s", flush=True)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = W[["dataset", "unit", "side", "dose"]].copy()
    meta["wid"] = np.arange(len(W))
    if not p_frame.exists():
        df = pd.DataFrame(frame_rows).merge(meta, on="wid")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p_frame)
    if not p_ctx.exists():
        df = pd.DataFrame(ctx_rows).merge(meta, on="wid")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p_ctx)


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    with RunRecord(out, config) as record:
        torch.backends.cuda.matmul.allow_tf32 = False
        (out / "config.json").write_text(json.dumps(config, indent=2))
        run_t5_probes(config, out, record)
        run_c3_probes(config, out, record)
        if torch.cuda.is_available():
            record.note("peak_gpu_memory_gib", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    print("done")


if __name__ == "__main__":
    main()
