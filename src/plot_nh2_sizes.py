"""CoDeC Figure 3-style plot of the NH2 main score on the four Chronos-T5 sizes (mini, small, base, large).

One column per model: blue box = unseen datasets, red box = seen (training) datasets, every dot one dataset (20 seen,
23 unseen; siblings and 2026 twins left out); the AUC (seen > unseen) above each column. Score: share of targets hurt by
a normal same-dataset context (S5, first value left out), from outputs/nh2_analysis/dataset_scores*.csv.

    uv run python src/plot_nh2_sizes.py   -> figures/7_codec_as_on_text/nh2_fig3_t5_sizes.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SIZES = [("mini", "20M"), ("small", "46M"), ("base", "200M"), ("large", "710M")]


def auc(a, b):
    d = np.asarray(a, float)[:, None] - np.asarray(b, float)[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def main():
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    rng = np.random.default_rng(0)
    for i, (size, params) in enumerate(SIZES):
        D = pd.read_csv(ROOT / "outputs" / "nh2_analysis" / f"dataset_scores{'' if size == 'small' else '_' + size}.csv")
        D = D[D.label.isin(["seen", "unseen"]) & (D.n >= 30)]
        for lab, col, off in [("unseen", "tab:blue", -0.18), ("seen", "tab:red", 0.18)]:
            y = D[D.label == lab].share.to_numpy()
            b = ax.boxplot(y, positions=[i + off], widths=0.3, showfliers=False)
            for k in ["boxes", "whiskers", "caps", "medians"]:
                for line in b[k]:
                    line.set_color(col); line.set_linewidth(1.6 if k == "medians" else 1.2)
            ax.scatter(i + off + rng.uniform(-0.09, 0.09, len(y)), y, s=14, color=col, alpha=0.65, zorder=3)
        a = auc(D[D.label == "seen"].share, D[D.label == "unseen"].share)
        ax.text(i, 1.02, f"{a:.2f}", transform=ax.get_xaxis_transform(), ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(SIZES)), [f"Chronos-T5 {s}\n({p})" for s, p in SIZES])
    ax.set_ylabel("share of targets hurt by the context")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Our score (share of targets hurt by a same-dataset context)   (numbers: AUC seen vs unseen)",
                 fontsize=10, pad=22)
    fig.legend(handles=[plt.Line2D([], [], color="tab:red", lw=6), plt.Line2D([], [], color="tab:blue", lw=6)],
               labels=["training data (seen)", "unseen data"], loc="upper center", ncol=2, frameon=False)
    fig.text(0.5, 0.005, "CoDeC's setup (no own past), scale S5, first value left out; 20 seen vs 23 unseen datasets, "
             "up to 1,000 targets each, 5 contexts per target; the same targets and contexts for every size.",
             ha="center", fontsize=8, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = ROOT / "figures" / "7_codec_as_on_text" / "nh2_fig3_t5_sizes.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("written", out)


if __name__ == "__main__":
    main()
