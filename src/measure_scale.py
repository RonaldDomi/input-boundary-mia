"""Scale search (G1c, 2026-12-18): each target scored alone (no context, no own history) after binning it with a grid
of scales around its own, to find the scale it was trained with. Chronos bins every training window with the scale of
its history, so a series seen in training is stored as one exact token string; scored with its own scale it becomes
another string (outputs/g1b_analysis: AUC 0.54 with its own scale vs 0.72 with the training scale, dose 64).

Grid: scale = own_scale(target) x 2^g for g from lo to hi in steps of step (log2 units). Stored per (target, g): the
mean log-prob of target values 2..64 only (no per-token arrays), so the output stays small.
Targets, models and datasets come from a measure_nohist config (seed, n_targets, datasets, models).

    CONFIG=jobs/g1c_scale.json uv run python src/measure_scale.py
Output: <out>/<model tag>/seed<s>/<dataset>.parquet (target, g, lp), config.json, run-*.json. Resumable.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import measure_nohist as M
from codec_ts import future_logprobs, load_model, own_scale
from run_record import RunRecord
from ts_data import download


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    out = Path(config["out"]); out.mkdir(parents=True, exist_ok=True)
    grid = np.arange(config["lo"], config["hi"] + 1e-9, config["step"])
    with RunRecord(out, config) as record:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in config["datasets"]:
            record.add_data(name, download(name))
        series = {d: M.trained_series(d) for d in config["datasets"]}
        for model_name in config["models"]:
            p = Path(model_name)
            tag = f"{p.parent.parent.name}_{p.name}" if p.exists() else p.name
            tok, model = load_model(model_name)
            for seed in config["target_seeds"]:
                for name in config["datasets"]:
                    path = out / tag / f"seed{seed}" / f"{name}.parquet"
                    if path.exists():
                        continue
                    S = series[name]
                    tg = M.select_datapoints(S, M.datapoints(S), config["n_targets"], seed)
                    pairs, keys = [], []
                    for i in range(len(tg)):
                        t = tg.future[i]; s0 = own_scale(t)
                        for g in grid:
                            ids, mask, lab, *_ = M.encode(tok, None, None, t, s0 * 2.0 ** g, 512)
                            pairs.append(dict(ids=ids, mask=mask, labels=lab)); keys.append((i, float(g)))
                    t0 = time.time()
                    lps = future_logprobs(model, pairs, batch_size=config["batch_size"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(pa.table({"target": [k[0] for k in keys], "g": pa.array([k[1] for k in keys], pa.float32()),
                                             "lp": pa.array([float(np.mean(np.asarray(v)[1:])) for v in lps], pa.float32())}), path)
                    print(f"  {tag} {name:24s} {len(pairs):7d} windows, {len(pairs) / (time.time() - t0):,.0f}/s", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print("done")


if __name__ == "__main__":
    main()
