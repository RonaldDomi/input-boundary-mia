"""Checks of measure_prefix's prefix-swap mode on the smoke output (outputs/swap_smoke, T5-mini), run locally:

    CONFIG=jobs/swap_smoke.json uv run python src/measure_prefix.py && uv run python src/check_swap.py

1. every target dataset gets exactly the same pieces for a given prefix name (the prefixes are fixed)
2. the piece filters hold: wiki pieces from series with a median in the band (over the "last" window), member
   pieces of wiki inside the last 1,826 values, at most 20% zeros, 256 values each
3. the reused encoder equals a plain forward pass for a swap prefix
4. a second run gives identical files
(the empty prefix = target alone and the dropped-target rule are the same code as the map runs: check_prefix.py)
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import measure_nohist as M
import measure_prefix as P
from codec_ts import future_logprobs, load_model, own_scale

ROOT = Path(__file__).resolve().parent.parent
cfg = json.loads((ROOT / "jobs" / "swap_smoke.json").read_text())
out = ROOT / cfg["out"] / "chronos-t5-mini" / "seed2"
specs = {p["name"]: p for p in cfg["prefixes"]}
ok = True


def report(name, good, detail):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'}  {name}: {detail}", flush=True)


pre = pd.concat([pd.read_parquet(f).assign(dataset=f.stem) for f in sorted((out / "prefixes").glob("*.parquet"))])
key = lambda r: str(list(zip(r.series, r.start, r.length)))
pre["pieces"] = pre.apply(key, axis=1)
n_variants = pre.groupby(["side", "set"])["pieces"].nunique()
report("the same pieces for every dataset", (n_variants == 1).all(), f"{len(n_variants)} prefix sets checked")

bad = []
for name, sp in specs.items():
    S = M.trained_series(sp["source"])
    rows = pre[(pre.side == name) & (pre.dataset == pre.dataset.iloc[0])]
    for _, r in rows.iterrows():
        for j, a, n in zip(r.series, r.start, r.length):
            c = S[j][a: a + n]
            obs = c[np.isfinite(c)]
            if n != 256 or np.mean(obs == 0) > sp["max_zero"]:
                bad.append((name, "length/zeros", j, a, n))
            if "last" in sp and a < len(S[j]) - sp["last"]:
                bad.append((name, "outside last window", j, a))
            if "median_band" in sp:
                w = S[j][-sp["last"]:] if "last" in sp else S[j]
                lo, hi = sp["median_band"]
                if not lo <= np.nanmedian(w) <= hi:
                    bad.append((name, "median outside band", j))
report("piece filters (length 256, <= 20% zeros, last window, median band)", not bad, f"{len(bad)} violations {bad[:3]}")

tok, model = load_model("amazon/chronos-t5-mini")
name = "wiki_daily_100k"
S = M.trained_series(name)
tg = M.select_datapoints(S, M.datapoints(S), cfg["n_targets"], 2)
lps = pd.read_parquet(out / "logprobs" / f"{name}.parquet")
worst = 0.0
for side in ["uber:M", "aemo:NM2026"]:
    r = pre[(pre.dataset == name) & (pre.side == side) & (pre["set"] == 0)].iloc[0]
    ids, mask = P.encoder_input(tok, M.trained_series(r.source), list(zip(r.series, r.start, r.length)))
    got = lps[(lps.side == side) & (lps["set"] == 0)].set_index("target")
    idx = got.index.to_numpy()[:10]
    lab = [M.encode(tok, None, None, tg.future[i], own_scale(tg.future[i]), 0)[2] for i in idx]
    plain = future_logprobs(model, [dict(ids=ids, mask=mask, labels=l) for l in lab], batch_size=4)
    worst = max(worst, float(np.abs(np.stack(plain) - np.stack(got.loc[idx, "logprobs"].to_numpy())).max()))
report("reused encoder = plain forward", worst < 1e-4, f"max |difference| {worst:.2e}")

second = ROOT / "outputs" / "swap_smoke_rerun"
shutil.rmtree(second, ignore_errors=True)
subprocess.run([sys.executable, str(ROOT / "src" / "measure_prefix.py")], check=True, capture_output=True,
               env={**os.environ, "CONFIG": str(ROOT / "jobs" / "swap_smoke.json"), "OUT": str(second)})
diff = sum(int(not pd.read_parquet(f).astype(str).equals(
               pd.read_parquet(second / "chronos-t5-mini" / "seed2" / kind / f.name).astype(str)))
           for kind in ("logprobs", "prefixes", "targets") for f in sorted((out / kind).glob("*.parquet")))
report("a second run gives identical files", diff == 0, f"{diff} files differ")
shutil.rmtree(second, ignore_errors=True)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
