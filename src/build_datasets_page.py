"""Build datasets.html (project root) from figures/9_dataset_circles/{experiments,datasets_meta}.csv.

The CSVs come from notebooks/dataset_circles.ipynb (Chronos-T5-small, no own past, scale S5, 500 experiments per
dataset). The page draws its charts itself (plain HTML/CSS/SVG + a little JS), so this script only computes summaries
and writes them into the page as JSON.

    uv run python src/build_datasets_page.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "figures" / "9_dataset_circles"
Q = [10, 25, 50, 75, 90]


def summaries():
    X = pd.read_csv(SRC / "experiments.csv")
    meta = pd.read_csv(SRC / "datasets_meta.csv").set_index("dataset")
    out = []
    for name, g in X.groupby("dataset", sort=False):
        m = meta.loc[name]
        d = dict(name=name, group=m.group, frequency=m.frequency, what=m.what, source=m.label_source,
                 series=int(m.series_used), datapoints=int(m.datapoints), targets=int(m.targets), n=len(g))
        for k, col in [("skip1", "delta_skip1"), ("all", "delta_all")]:
            v = g[col].to_numpy()
            d[f"helped_{k}"] = float((v > 0).mean())
            d[f"q_{k}"] = [float(x) for x in np.percentile(v, Q)]
        out.append(d)
    return out


def main():
    data = summaries()
    med = {(grp, k): float(np.median([d[f"helped_{k}"] for d in data if d["group"] == grp]))
           for grp in ["seen", "unseen"] for k in ["skip1", "all"]}
    page = (Path(__file__).with_name("datasets_page_template.html").read_text()
            .replace("__DATA__", json.dumps(data))
            .replace("__SEEN_SKIP1__", f"{med[('seen', 'skip1')]:.0%}").replace("__UNSEEN_SKIP1__", f"{med[('unseen', 'skip1')]:.0%}")
            .replace("__SEEN_ALL__", f"{med[('seen', 'all')]:.0%}").replace("__UNSEEN_ALL__", f"{med[('unseen', 'all')]:.0%}"))
    (ROOT / "datasets.html").write_text(page)
    print("written datasets.html;", {f"{g} {k}": f"{v:.0%}" for (g, k), v in med.items()})


if __name__ == "__main__":
    main()
