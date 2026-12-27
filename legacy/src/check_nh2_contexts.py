"""Local checks of the NH2 additions to measure_nohist (no GPU). Run before any NH2 job.

(a) global, other, noise and shuffled contexts are identical to the previous code (NH1 S5 settings, seed 0);
(b) every same_part context comes from the target's part (unless flagged fallback) and never from the target's own
    datapoint or its neighbours; (c) ctx_same_series agrees with ctx_series; (d) scores of a few targets on CPU match the
    stored NH1 S5 rows of the GPU run (within 2e-3).

    uv run python src/check_nh2_contexts.py <path to the previous measure_nohist.py>
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_nohist as M  # noqa: E402
from codec_ts import future_logprobs, load_model  # noqa: E402
from ts_data import parts_of  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NH1 = json.loads((ROOT / "jobs" / "nh1_small_s5.json").read_text())
NH1_OTHER = dict(zip(NH1["datasets"], NH1["datasets"][1:] + NH1["datasets"][:1]))
PARTS = {"m4_daily": "category", "kdd_cup_2018": "measurement", "weather": "subset"}
KINDS = ["same", "other", "noise", "shuffled"]


def load_old(path):
    spec = importlib.util.spec_from_file_location("measure_nohist_old", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    old = load_old(sys.argv[1])
    for name in ["m4_daily", "kdd_cup_2018", "weather", "ett1"]:
        S, other = M.trained_series(name), NH1_OTHER[name]
        dps, O = M.datapoints(S), M.trained_series(other)
        Od = M.datapoints(O)
        tg = M.select_datapoints(S, dps, 100, 0)
        lab = parts_of(name, PARTS[name]) if name in PARTS else None
        by = {}
        if lab is not None:
            for d in dps:
                by.setdefault(str(lab[d[0]]), []).append(d)
        n_same_part = n_fallback = 0
        for i in range(min(40, len(tg))):
            tpart = str(lab[tg.pool_index[i]]) if lab is not None else None
            for run in range(5):
                o_ctx, o_same, o_src = old.contexts(KINDS, name, other, S, dps, O, Od, tg, i, run, 0)
                kinds = KINDS + (["same_part"] if lab is not None else [])
                n_ctx, n_same, n_src, where = M.contexts(kinds, name, other, S, dps, O, Od, tg, i, run, 0,
                                                         by.get(tpart) if lab is not None else None)
                assert o_src == n_src, (name, i, run)                                         # (a)
                for k in KINDS:
                    assert np.array_equal(o_ctx[k], n_ctx[k], equal_nan=True), (name, i, run, k)
                if lab is not None:                                                            # (b)
                    d, j, s, fb = where["same_part"]
                    assert d == name
                    if fb:
                        n_fallback += 1
                    else:
                        n_same_part += 1
                        assert str(lab[j]) == tpart, (name, i, run)
                        assert not (j == tg.pool_index[i] and abs(s - tg.start[i]) <= M.PIECE)
                        assert np.array_equal(n_ctx["same_part"], S[j][s: s + len(n_ctx["same_part"])], equal_nan=True)
        print(f"(a,b) {name}: old and new contexts identical; same_part matched {n_same_part}, fallback {n_fallback}")

    # (c, d): rows and scores for 3 targets of m4_daily against the stored GPU run
    tok, model = load_model("amazon/chronos-t5-small")
    name = "m4_daily"
    S, dps = M.trained_series(name), M.datapoints(M.trained_series(name))
    O = M.trained_series(NH1_OTHER[name])
    tg = M.select_datapoints(S, dps, 100, 0)
    sub = M.DPTargets(S, tg.chosen[:3])
    lab = parts_of(name, "category")
    by = {}
    for d in dps:
        by.setdefault(str(lab[d[0]]), []).append(d)
    config = dict(NH1, conditions=KINDS + ["same_part"])
    rows, pairs = M.dataset_rows(tok, config, name, NH1_OTHER[name], S, dps, O, M.datapoints(O), sub, 0, None, lab, by)
    for r in rows:                                                                             # (c)
        if r["condition"] != "none":
            assert r["ctx_same_series"] == int(r["ctx_dataset"] == name and r["ctx_series"] == sub.pool_index[r["target"]])
    lp = future_logprobs(model, pairs, batch_size=32)
    stored = pq.read_table(ROOT / "outputs/nh1_small_s5/chronos-t5-small/seed0/logprobs/m4_daily.parquet").to_pandas()
    worst = 0.0
    for r, v in zip(rows, lp):
        if r["condition"] == "same_part":
            continue
        ref = stored[(stored.target == r["target"]) & (stored.run == r["run"]) & (stored.condition == r["condition"])]
        assert len(ref) == 1 and ref.context_values.iloc[0] == r["context_values"]
        worst = max(worst, float(np.max(np.abs(np.asarray(ref.logprobs.iloc[0]) - np.asarray(v)))))
    print(f"(c) ctx_same_series consistent; (d) max |CPU - stored GPU| log-prob difference: {worst:.2e}")
    assert worst < 2e-3


if __name__ == "__main__":
    main()
