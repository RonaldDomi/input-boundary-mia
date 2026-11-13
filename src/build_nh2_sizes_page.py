"""Build docs/nh2-sizes.html: the CoDeC Figure 3-style plot of the four Chronos-T5 sizes (as
src/plot_nh2_sizes.py), interactive: hovering or clicking a dot highlights the same dataset in every column.

    uv run python src/build_nh2_sizes_page.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIZES = [("mini", "20M"), ("small", "46M"), ("base", "200M"), ("large", "710M")]


def main():
    rows = {}
    for size, _ in SIZES:
        D = pd.read_csv(ROOT / "outputs" / "nh2_analysis" / f"dataset_scores{'' if size == 'small' else '_' + size}.csv")
        for r in D[D.label.isin(["seen", "unseen"]) & (D.n >= 30)].itertuples():
            d = rows.setdefault(r.dataset, dict(id=r.dataset, label=r.label, n=int(r.n), share={}))
            d["share"][size] = round(float(r.share), 4)
    data = sorted(rows.values(), key=lambda d: d["id"])
    assert all(len(d["share"]) == len(SIZES) for d in data)
    html = (Path(__file__).with_name("nh2_sizes_template.html").read_text()
            .replace("__DATA__", json.dumps(data)).replace("__SIZES__", json.dumps(SIZES)))
    (ROOT / "docs" / "nh2-sizes.html").write_text(html)
    print(f"written docs/nh2-sizes.html ({len(data)} datasets)")


if __name__ == "__main__":
    main()
