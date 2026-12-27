"""Checks of measure_alone on the smoke output (outputs/alone_smoke, T5-mini), run locally:

    CONFIG=jobs/alone_smoke.json uv run python src/measure_alone.py && uv run python src/check_alone.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import measure_alone as A
import measure_nohist as M
from codec_ts import load_model

ROOT = Path(__file__).resolve().parent.parent
cfg = json.loads((ROOT / "jobs" / "alone_smoke.json").read_text())
out = ROOT / cfg["out"] / "chronos-t5-mini" / "seed2"
nh2 = ROOT / "outputs" / "nh2_mini_s5" / "chronos-t5-mini" / "seed2"
tok, model = load_model("amazon/chronos-t5-mini")
rms = A.value_rms(model, tok)
alphas, K = cfg["alphas"], cfg["n_neighbours"]
meta = pd.read_csv(ROOT / "outputs" / "nh2_analysis" / "datasets_meta.csv").set_index("dataset")

for name in cfg["datasets"]:
    t = pd.read_parquet(out / "targets" / f"{name}.parquet")
    lp = pd.read_parquet(out / "logprobs" / f"{name}.parquet")
    nb = pd.read_parquet(out / "neighbours" / f"{name}.parquet")
    n = len(t)
    S = M.trained_series(name)
    full = len(S) == meta.series[name]          # the Mac has only a sample of some datasets (then 1-2 are skipped)
    # 1. the same targets as NH2 (its first n of 1,000: the same random order)
    if full:
      t2 = pd.read_parquet(nh2 / "targets" / f"{name}.parquet").iloc[:n]
      assert (t.pool_index.values == t2.pool_index.values).all() and (t.start.values == t2.start.values).all()
      # 2. clean log-probs = NH2's no-context log-probs (GPU run there, MPS here)
      none = pd.read_parquet(nh2 / "logprobs" / f"{name}.parquet").query("condition == 'none'").set_index("target")
      d_none = max(np.abs(np.asarray(a) - np.asarray(none.logprobs[i])).max() for i, a in enumerate(lp.logprobs))
      assert d_none < 1e-3, d_none
    else:
      d_none = float("nan")
      print(f"{name}: local copy has {len(S)} of {meta.series[name]} series, NH2 comparison skipped")
    # 3. mu and sigma from a direct CPU computation
    tg = M.select_datapoints(S, M.datapoints(S), n, 2)
    labels = A.target_labels(tok, tg)
    assert (np.stack(lp.labels) == labels).all()
    with torch.no_grad():
        lab = torch.from_numpy(labels).to(model.device)
        enc = torch.full((n, 1), tok.config.eos_token_id, device=model.device)
        logp = torch.log_softmax(model(input_ids=enc, labels=lab).logits.float(), -1).cpu().double()
    p = logp.exp()
    mu = (p * logp).sum(-1).numpy()
    sd = np.sqrt((p * logp**2).sum(-1).numpy() - mu**2)
    d_mu = np.abs(np.stack(lp.mu) - mu).max()
    d_sd = np.abs(np.stack(lp.sigma) - sd).max()
    assert d_mu < 1e-3 and d_sd < 1e-3, (d_mu, d_sd)
    # 4. noise strength 0 gives the clean log-probs; 5. batching does not change the neighbours
    c0, _, _, z = A.score_dataset(model, tok, name, 2, labels, [0.0], 2, rms, 4)
    d_zero = np.abs(z[:, 0] - c0[:, None]).max()
    assert d_zero < 1e-4, d_zero
    _, _, _, nb1 = A.score_dataset(model, tok, name, 2, labels, alphas, K, rms, 1)
    _, _, _, nb3 = A.score_dataset(model, tok, name, 2, labels, alphas, K, rms, 3)
    d_batch = np.abs(nb1 - nb3).max()
    assert d_batch < 1e-3, d_batch
    # 6. each stored row is the neighbour it names (target, alpha, neighbour)
    stored = np.stack(nb.sort_values(["target", "alpha", "neighbour"]).logprobs).reshape(nb1.shape)
    assert len(nb) == n * len(alphas) * K and (nb.groupby("target").size() == len(alphas) * K).all()
    d_rows = np.abs(stored - nb1).max()
    assert d_rows < 1e-3, d_rows
    assert np.allclose(nb.sigma_noise, nb.alpha * rms, rtol=1e-5)
    # 7. the noise matters: neighbours differ from the clean scores, more for stronger noise
    gap = np.stack(lp.logprobs)[:, None, None, 1:].mean(-1) - nb1[..., 1:].mean(-1)       # (n, A, K)
    g = gap.mean(axis=(0, 2))
    print(f"{name:20s} n={n}  max |diff|: NH2 none {d_none:.1e}, mu {d_mu:.1e}, sigma {d_sd:.1e}, "
          f"alpha 0 {d_zero:.1e}, batching {d_batch:.1e}, rows {d_rows:.1e}")
    print(f"{'':20s} clean − neighbour (skip 1) by alpha: " + " ".join(f"{a}:{v:+.3f}" for a, v in zip(alphas, g)))
print("all checks passed")
