"""Q4: how much Chronos-2's target row attends to its context (docs/quantile-plan.md, Q-F).

For a subset of targets per dataset and a few conditions, one forward pass with attention weights (output_attentions switches Chronos-2 to its eager attention):
  group conditions  share of the target row's group attention that goes to the context rows (per layer, averaged
                    over heads and over the target's observed and future patches); 1 - share = attention to itself
  prefix conditions share of the target row's time attention (from its future patches) that goes to prefix patches,
                    divided by the prefix's share of the observed patches (1 = as much as a uniform spread)
Stored per (target, condition, layer). The forecasts themselves are in Q1; this job adds only attention.

    CONFIG=jobs/q4_mechanism.json uv run python src/mechanism_q.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from codec_q import load_chronos2
from measure_q import condition_input, model_tag
from measure_ts import check_same_settings, write_parquet
from run_record import RunRecord
from ts_data import CATALOGUE, download, load, select_targets

PATCH = 16


@torch.no_grad()
def attention_shares(model, task, horizon=64):
    """Per layer: (group share to context rows, prefix share of time attention relative to uniform)."""
    rows = task.rows
    width = -(-max(len(r.context) for r in rows) // PATCH) * PATCH
    n_out = -(-horizon // PATCH)
    ctx = np.full((len(rows), width), np.nan, dtype=np.float32)
    fut = np.full((len(rows), n_out * PATCH), np.nan, dtype=np.float32)
    for r, row in enumerate(rows):
        ctx[r, width - len(row.context):] = row.context
        if row.future_cov is not None:
            fut[r, : len(row.future_cov)] = row.future_cov[: n_out * PATCH]
    force = rows[0].force
    model.instance_norm.forced = (torch.tensor([force[0] if force else np.nan] + [np.nan] * (len(rows) - 1))[:, None],
                                  torch.tensor([force[1] if force else np.nan] + [np.nan] * (len(rows) - 1))[:, None])
    try:
        out = model(context=torch.tensor(ctx, device=model.device), group_ids=torch.zeros(len(rows), dtype=torch.long,
                    device=model.device), future_covariates=torch.tensor(fut, device=model.device),
                    num_output_patches=n_out, output_attentions=True)
    finally:
        model.instance_norm.forced = None
    n_ctx_patches = width // PATCH
    observed = ~np.isnan(ctx[0].reshape(-1, PATCH)).all(axis=1)
    prefix_patches = n_ctx_patches - int(np.ceil(128 / PATCH))          # the own history is the last 128 values
    group, prefix = [], []
    for g_w, t_w in zip(out.enc_group_self_attn_weights, out.enc_time_self_attn_weights):
        # group weights: (time, heads, q_rows, k_rows); the target is row 0
        g = g_w[:, :, 0, :].float().mean(dim=1)                          # (time, rows)
        group.append(float(g[:, 1:].sum(dim=-1).mean()) if len(rows) > 1 else 0.0)
        # time weights: (rows, heads, q_time, k_time); queries = the target's future patches
        t = t_w[0, :, -n_out:, :n_ctx_patches].float().mean(dim=(0, 1)).cpu().numpy()   # (context patches,)
        if prefix_patches > 0 and observed[:prefix_patches].any():
            share = t[:prefix_patches][observed[:prefix_patches]].sum() / max(t[observed[:n_ctx_patches]].sum(), 1e-12)
            uniform = observed[:prefix_patches].sum() / observed.sum()
            prefix.append(float(share / uniform))
        else:
            prefix.append(np.nan)
    return group, prefix


def main():
    config = json.loads(Path(os.environ["CONFIG"]).read_text())
    if "OUT" in os.environ:
        config["out"] = os.environ["OUT"]
    config.setdefault("datasets", list(CATALOGUE))
    out = Path(config["out"])
    out.mkdir(parents=True, exist_ok=True)
    datasets = config["datasets"]
    other_of = dict(zip(datasets, datasets[1:] + datasets[:1]))
    with RunRecord(out, config) as record:
        check_same_settings(out, config)
        for name in datasets:
            record.add_data(name, download(name))
        for model_name in config["models"]:
            tag = model_tag(model_name)
            model = load_chronos2(model_name)
            cache = {}
            for name in datasets:
                path = out / tag / f"{name}.parquet"
                if path.exists():
                    continue
                for n in (name, other_of[name]):
                    if n not in cache:
                        cache[n] = select_targets(n, load(n)[0], n=config["n_targets"], seed=0)
                tg, other_tg = cache[name], cache[other_of[name]]
                recs = []
                for i in range(len(tg)):
                    for cond in config["conditions"]:
                        task, n_ctx = condition_input(cond, name, tg, i, 0, 0, other_tg, True)
                        group, prefix = attention_shares(model, task)
                        for layer, (g, p) in enumerate(zip(group, prefix)):
                            recs.append(dict(dataset=name, target=i, condition=cond["name"], layer=layer,
                                             group_share=g, prefix_rel=p))
                write_parquet(pa.Table.from_pylist(recs), path)
                print(f"  {tag} {name}: {len(recs)} rows", flush=True)
            del model
    print("done")


if __name__ == "__main__":
    main()
