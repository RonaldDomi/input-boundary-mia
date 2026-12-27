"""TW6 step 1: dataset scores (primary pre_same_matched, qloss9; seeds 0/1 averaged) for every quantile model on
all 49 datasets, from saved outputs only. Writes outputs/tw6_analysis/tw6_scores.csv. Then: src/tw6_tests.py.

    uv run python src/tw6_scores.py
"""
import itertools, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from fig3_ts import dataset_scores  # noqa: E402

OUT = ROOT / "outputs"
COND, COL = "pre_same_matched", "qloss9"
# label-model key -> [(folder, model tag)] (old 34 datasets, then new 15)
SRC = {
    "chronos-2": [("ts_q1_sweep", "chronos-2"), ("tw6_newdata", "chronos-2")],
    "chronos-2-synth": [("ts_q1_sweep", "chronos-2-synth"), ("tw6_newdata", "chronos-2-synth")],
    "chronos-bolt": [("ta4_ourbench", "chronos-bolt-base"), ("tw6_newdata", "chronos-bolt-base")],
    "tirex-1.0": [("tw1_tirex", "TiRex"), ("tw6_newdata", "TiRex")],
    "tirex-1.1-gifteval": [("tw1_tirex", "TiRex-1.1-gifteval"), ("tw6_newdata", "TiRex-1.1-gifteval")],
    "timesfm-2.5": [("ts_q2_timesfm", "timesfm-2.5-200m-pytorch"), ("tw6_newdata", "timesfm-2.5-200m-pytorch")],
    "timesfm-2.0": [("ta4_ourbench", "timesfm-2.0-500m-pytorch"), ("tw6_newdata", "timesfm-2.0-500m-pytorch")],
    "toto-2.0-base": [("tw4_toto", "Toto-2.0-2.5B"), ("tw6_newdata", "Toto-2.0-2.5B")],
    "toto-2.0-ft": [("tw4_toto", "Toto-2.0-2.5B-FT"), ("tw6_newdata", "Toto-2.0-2.5B-FT")],
    "tirex-2-gifteval-pretrain": [("tw5_tirex2", "TiRex-2-gifteval-pretrain"), ("tw6_newdata", "TiRex-2-gifteval-pretrain")],
    "tirex-2-gifteval-zs": [("tw5_tirex2", "TiRex-2-gifteval-zs"), ("tw6_newdata", "TiRex-2-gifteval-zs")],
    "tirex-2-fevbench": [("tw5_tirex2", "TiRex-2-fevbench"), ("tw6_newdata", "TiRex-2-fevbench")],
}
for v in ["1.0", "1.1"]:
    for s in ["small", "base", "large"]:
        SRC[f"moirai-{v}-{s}"] = [("tw3_moirai_v2", f"moirai-{v}-R-{s}"), ("tw6_newdata_moirai", f"moirai-{v}-R-{s}")]


def one(args):
    key, folder, tag, seed, path = args
    try:
        r = dataset_scores(path, COL, COND, False)
    except Exception as e:  # missing condition etc.
        return dict(key=key, folder=folder, seed=seed, dataset=Path(path).stem, err=str(e)[:80])
    return dict(key=key, folder=folder, seed=seed, dataset=Path(path).stem, **r)


def main():
    jobs = []
    for key, srcs in SRC.items():
        for folder, tag in srcs:
            for sd in ["seed0", "seed1"]:
                for p in sorted((OUT / folder / tag / sd / "qloss").glob("*.parquet")):
                    jobs.append((key, folder, tag, sd, str(p)))
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    if "err" in df:
        bad = df[df.err.notna()]
        print("errors:", len(bad), bad.groupby(["key", "folder"]).size().to_dict())
        df = df[df.err.isna()]
    df = df.groupby(["key", "folder", "dataset"], as_index=False)[["codec", "loss", "mink"]].mean()
    df.to_csv(OUT / "tw6_analysis" / "tw6_scores.csv", index=False)
    print("rows", len(df))


if __name__ == "__main__":
    main()
