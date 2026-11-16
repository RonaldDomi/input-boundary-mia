"""Facts per dataset for the NH2 pages: label, Chronos group, domain, note, time step, number of series and of
datapoints (pieces of up to 512 values, as measure_nohist cuts them). Needs the full data (run on the workspace).

    uv run python src/nh2_datasets_meta.py   -> outputs/nh2_analysis/datasets_meta.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_nohist as M  # noqa: E402
from ts_data import ALL_DATASETS, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = []
    for name in json.loads((ROOT / "jobs" / "nh2_small_s5.json").read_text())["datasets"]:
        c = ALL_DATASETS[name]
        S = M.trained_series(name)
        rows.append(dict(dataset=name, label=c["label"], group=c.get("group", ""), domain=c.get("domain", ""),
                         note=c.get("note", ""), step=str(load(name)[1]), series=len(S),
                         datapoints=len(M.datapoints(S))))
        print(rows[-1], flush=True)
    out = ROOT / "outputs" / "nh2_analysis" / "datasets_meta.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main()
