"""Checks of measure_prefix on the smoke output (outputs/prefix_smoke, T5-mini), run locally:

    CONFIG=jobs/prefix_smoke.json uv run python src/measure_prefix.py && uv run python src/check_prefix.py

1. empty prefix: the reused-encoder scoring with only the end token equals the target-alone runs' clean log-probs
2. reused encoder = plain model call: the same prefix + target through codec_ts.future_logprobs (one full forward)
3. batch size does not change the scores
4. the twin pair gets the same non-member prefix (wiki_daily_100k, wiki_pageviews_2026)
5. no kept target touches a prefix piece of its own dataset; dropped targets do
6. the prefixes follow the map (source, part, units) and fill as much as the source allows
7. a second run of the same config gives identical files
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
cfg = json.loads((ROOT / "jobs" / "prefix_smoke.json").read_text())
pmap = json.loads((ROOT / cfg["map"]).read_text())["map"]
out = ROOT / cfg["out"] / "chronos-t5-mini" / "seed2"
alone = ROOT / "outputs" / "alone_mini" / "chronos-t5-mini" / "seed2"
tok, model = load_model("amazon/chronos-t5-mini")
ok = True


def report(name, good, detail):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'}  {name}: {detail}", flush=True)


def labels_of(tg, idx):
    return np.stack([M.encode(tok, None, None, tg.future[i], own_scale(tg.future[i]), 0)[2] for i in idx])


# 1. empty prefix = alone
worst = 0.0
for name in cfg["datasets"]:
    S = M.trained_series(name)
    tg = M.select_datapoints(S, M.datapoints(S), cfg["n_targets"], 2)
    idx = np.arange(len(tg))
    lp = P.score_with_prefix(model, np.array([tok.config.eos_token_id]), np.array([True]), labels_of(tg, idx), 64)
    a = pd.read_parquet(alone / "logprobs" / f"{name}.parquet").set_index("target")
    worst = max(worst, float(np.abs(lp - np.stack(a.loc[idx, "logprobs"].to_numpy())).max()))
report("empty prefix = target alone", worst < 1e-4, f"max |difference| {worst:.2e} over {len(cfg['datasets'])} datasets")

# 2. reused encoder = plain forward; 3. batch size
worst2 = worst3 = 0.0
for name in ["wiki_daily_100k", "solar_1h", "saugeenday"]:
    S = M.trained_series(name)
    tg = M.select_datapoints(S, M.datapoints(S), cfg["n_targets"], 2)
    pre = pd.read_parquet(out / "prefixes" / f"{name}.parquet")
    lps = pd.read_parquet(out / "logprobs" / f"{name}.parquet")
    for _, r in pre[pre["set"] == 0].iterrows():
        src = M.trained_series(r.source)
        ids, mask = P.encoder_input(tok, src, list(zip(r.series, r.start, r.length)))
        got = lps[(lps.side == r.side) & (lps["set"] == 0) & (lps["shape"] == r["shape"])].set_index("target")
        idx = got.index.to_numpy()[:12]
        lab = labels_of(tg, idx)
        plain = future_logprobs(model, [dict(ids=ids, mask=mask, labels=l) for l in lab], batch_size=4)
        stored = np.stack(got.loc[idx, "logprobs"].to_numpy())
        worst2 = max(worst2, float(np.abs(np.stack(plain) - stored).max()))
        other_batch = P.score_with_prefix(model, ids, mask, lab, 5)
        worst3 = max(worst3, float(np.abs(other_batch - stored).max()))
report("reused encoder = plain forward", worst2 < 1e-4, f"max |difference| {worst2:.2e}")
report("batch size does not matter", worst3 < 1e-4, f"max |difference| {worst3:.2e}")

# 4. twin pair: the same non-member prefix
a = pd.read_parquet(out / "prefixes" / "wiki_daily_100k.parquet")
b = pd.read_parquet(out / "prefixes" / "wiki_pageviews_2026.parquet")
cols = ["set", "shape", "source", "series", "start", "length"]
same = all(a[a.side == "nm"][c].map(str).tolist() == b[b.side == "nm"][c].map(str).tolist() for c in cols)
report("twin pair shares the non-member prefix", same, f"source {a[a.side == 'nm'].source.iloc[0]}")

# 5. dropped targets; 6. map, filters and lengths
bad, drops, notes = 0, {}, []
for name in cfg["datasets"]:
    t = pd.read_parquet(out / "targets" / f"{name}.parquet")
    pre = pd.read_parquet(out / "prefixes" / f"{name}.parquet")
    own = [(j, s) for _, r in pre[pre.source == name].iterrows() for j, s in zip(r.series, r.start)]
    for _, r in t.iterrows():
        hit = any(P.touches(p, (r.pool_index, r.start)) for p in own)
        bad += int(hit == r.kept)
    drops[name] = int((~t.kept).sum())
    for side in ("nm", "m"):
        spec, rows = pmap[name][side], pre[pre.side == side]
        assert (rows.source == spec["source"]).all() and (rows.kind == spec["kind"]).all(), (name, side)
        assert (rows["filter"] == (spec.get("part") or spec.get("units") or "")).all(), (name, side)
        for shape, (L, count) in P.SHAPES.items():
            r = rows[rows["shape"] == shape]
            lens = sorted({n for x in r.length for n in x})
            notes.append(f"{name}/{side}/{shape}: {spec['source']}{'/' + rows['filter'].iloc[0] if rows['filter'].iloc[0] else ''} "
                         f"pieces of {lens}, {len({(j, s) for x, y in zip(r.series, r.start) for j, s in zip(x, y)})} "
                         f"distinct pieces in {len(r)} sets")
report("dropped targets are exactly those touching their own dataset's prefix pieces", bad == 0,
       f"{bad} wrong; dropped per dataset {drops}")
sol = pd.read_parquet(out / "prefixes" / "solar_1h.parquet")
sol = sol[sol.side == "nm"]
src = M.trained_series("wind_farms_hourly_2026")
starts = pd.read_parquet(P.EXTRA_DIR / "wind_farms_hourly_2026.parquet", columns=["start"])["start"]
kinds = {P.unit_kind(src[j], (pd.Timestamp(starts[j]).hour + np.arange(len(src[j]))) % 24) for x in sol.series for j in x}
report("solar_1h non-member pieces are solar-like AEMO units", kinds == {"solar-like"}, str(kinds))
fm = pd.read_parquet(out / "prefixes" / "fred_md.parquet")
parts = M.parts_of("m4_monthly", "category")
fk = {parts[j] for x in fm[fm.side == "m"].series for j in x}
report("fred_md member pieces come from the M4 Macro part", fk == {"Macro"}, str(fk))
print("\n".join("      " + n for n in notes))

# 7. reproducible
second = ROOT / "outputs" / "prefix_smoke_rerun"
shutil.rmtree(second, ignore_errors=True)
subprocess.run([sys.executable, str(ROOT / "src" / "measure_prefix.py")], check=True, capture_output=True,
               env={**os.environ, "CONFIG": str(ROOT / "jobs" / "prefix_smoke.json"), "OUT": str(second)})
diff = 0
for kind in ("logprobs", "prefixes", "targets"):
    for f in sorted((out / kind).glob("*.parquet")):
        x, y = pd.read_parquet(f), pd.read_parquet(second / "chronos-t5-mini" / "seed2" / kind / f.name)
        diff += int(not x.astype(str).equals(y.astype(str)))
report("a second run gives identical files", diff == 0, f"{diff} files differ")
shutil.rmtree(second, ignore_errors=True)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
