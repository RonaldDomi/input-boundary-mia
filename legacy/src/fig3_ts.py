"""CoDeC's Figure 3 / Table 1 for time-series models, from saved results only (no new model runs).

One column per model: every dataset's contamination score, seen (red) vs unseen (blue), for our score and two
static baselines (loss, Min-K%), plus a "Cumulative" column pooling all model–dataset pairs. Table: dataset-level
AUC per model and cumulative (as CoDeC's Table 1). Cousins/ambiguous datasets are left out, as everywhere.

Sources (each model's own pre-registered primary condition and its own labels, src/labels.py / ts_data.CATALOGUE):
  Chronos-T5 tiny..large   outputs/ts_e2_sweep, per-step log-probs; our score = share of targets whose log-prob drops
                           with same-dataset context ("same", shared scale)
  Chronos-2, Chronos-2-small, Chronos-2-Synth   outputs/ts_q1_sweep, scaled quantile loss (13 levels); "pre_same"
  TimesFM-2.5              outputs/ts_q2_timesfm, quantile loss (9 levels); "pre_same"
  Chronos-Bolt, TiRex      outputs/ta4_ourbench, quantile loss (9 levels); "pre_same_matched"
Loss baseline: mean log-prob (T5) or minus the mean quantile loss (others) without context: higher = seen.
Min-K%: mean of the worst 20% of steps, same sign. Dataset scores are averaged over the two target seeds.
Chronos-2-Synth saw no real data: it is drawn with Chronos-2's labels as a control and kept out of the Cumulative.

    uv run python src/fig3_ts.py      # writes figures/5_all_models_fig3/fig3_ts.png and outputs/fig3_ts/table1.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import CHRONOS_2, CHRONOS_T5, TIMESFM_25  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def _rows(path, column):
    t = pq.read_table(path, columns=["target", "run", "condition", column])
    lists = t.column(column).combine_chunks()
    n = pc.list_value_length(lists).to_numpy()
    flat = pc.list_flatten(lists).to_numpy(zero_copy_only=False)
    parent = pc.list_parent_indices(lists).to_numpy(zero_copy_only=False)
    df = t.drop_columns([column]).to_pandas()
    df["mean"] = np.bincount(parent, weights=flat, minlength=len(n)) / np.maximum(n, 1)
    # Min-K%: worst 20% of steps (lowest log-prob, or highest loss)
    worst = []
    for v in lists.to_pylist():
        v = np.sort(np.asarray(v, dtype=float))
        k = max(1, int(np.ceil(0.2 * len(v))))
        worst.append(v[:k].mean() if column == "logprobs" else v[-k:].mean())
    df["worst"] = worst
    return df


def dataset_scores(path, column, cond, higher_is_better):
    """(our score, loss baseline, Min-K%) for one dataset file; all oriented so that higher = more seen-like."""
    df = _rows(path, column)
    none = df[df.condition == "none"].set_index("target")
    ctx = df[df.condition == cond].groupby("target")["mean"].mean()
    sign = 1.0 if higher_is_better else -1.0
    delta = sign * (ctx - none["mean"].reindex(ctx.index))     # change in "goodness" with context
    return dict(codec=float((delta < 0).mean()), loss=sign * float(none["mean"].mean()),
                mink=sign * float(none["worst"].mean()))


MODELS = [  # (label shown, folder, model tag, file subfolder, column, condition, higher_is_better, labels)
    *[(f"Chronos-T5 {s}", "ts_e2_sweep", f"chronos-t5-{s}", "logprobs", "logprobs", "same", True, CHRONOS_T5)
      for s in ["tiny", "mini", "small", "base", "large"]],
    ("Chronos-Bolt base", "ta4_ourbench", "chronos-bolt-base", "qloss", "qloss9", "pre_same_matched", False, CHRONOS_T5),
    ("TiRex", "ta4_ourbench", "TiRex", "qloss", "qloss9", "pre_same_matched", False, CHRONOS_T5),
    ("Chronos-2 small", "ts_q1_sweep", "chronos-2-small", "qloss", "qloss13", "pre_same", False, CHRONOS_2),
    ("Chronos-2", "ts_q1_sweep", "chronos-2", "qloss", "qloss13", "pre_same", False, CHRONOS_2),
    ("TimesFM-2.5", "ts_q2_timesfm", "timesfm-2.5-200m-pytorch", "qloss", "qloss9", "pre_same", False, TIMESFM_25),
    ("Chronos-2-Synth (control)", "ts_q1_sweep", "chronos-2-synth", "qloss", "qloss13", "pre_same", False, CHRONOS_2),
]


def collect():
    rows = []
    for name, folder, tag, sub, column, cond, hib, labels in MODELS:
        for seed_dir in sorted((OUT / folder / tag).glob("seed*")):
            for path in sorted((seed_dir / sub).glob("*.parquet")):
                lab = labels.get(path.stem)
                if lab not in ("seen", "unseen"):
                    continue
                rows.append(dict(model=name, seed=seed_dir.name, dataset=path.stem, label=lab,
                                 **dataset_scores(path, column, cond, hib)))
        print(f"{name}: done", flush=True)
    df = pd.DataFrame(rows)
    return df.groupby(["model", "dataset", "label"], as_index=False)[["codec", "loss", "mink"]].mean()


def auc(scores, labels):
    s, u = scores[labels == "seen"], scores[labels == "unseen"]
    d = s[:, None] - u[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def table(df):
    rows = []
    order = [m[0] for m in MODELS]
    for m in order:
        g = df[df.model == m]
        rows.append(dict(model=m, n_seen=int((g.label == "seen").sum()), n_unseen=int((g.label == "unseen").sum()),
                         **{k: auc(g[k].to_numpy(), g.label.to_numpy()) for k in ["codec", "loss", "mink"]}))
    g = df[~df.model.str.contains("Synth")]
    rows.append(dict(model="Cumulative", n_seen=int((g.label == "seen").sum()), n_unseen=int((g.label == "unseen").sum()),
                     **{k: auc(g[k].to_numpy(), g.label.to_numpy()) for k in ["codec", "loss", "mink"]}))
    return pd.DataFrame(rows)


def figure(df, tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [m[0] for m in MODELS] + ["Cumulative"]
    panels = [("codec", "Our score (share of targets hurt by the prefix)"), ("loss", "Loss baseline"),
              ("mink", "Min-K% baseline")]
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    rng = np.random.default_rng(0)
    for ax, (key, title) in zip(axes, panels):
        for i, m in enumerate(order):
            g = df[~df.model.str.contains("Synth")] if m == "Cumulative" else df[df.model == m]
            for j, (lab, col) in enumerate([("unseen", "#2a78d6"), ("seen", "#d63c2a")]):
                v = g.loc[g.label == lab, key].to_numpy()
                x = i + (j - 0.5) * 0.36
                ax.boxplot(v, positions=[x], widths=0.3, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor="none", edgecolor=col), medianprops=dict(color=col),
                           whiskerprops=dict(color=col), capprops=dict(color=col))
                ax.scatter(x + rng.uniform(-0.09, 0.09, len(v)), v, s=6, color=col, alpha=0.5)
            a = tab.loc[tab.model == m, key].iloc[0]
            ax.text(i, ax.get_ylim()[1] if False else 1.02, f"{a:.2f}", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8, color="0.25")
        ax.set_title(title + "   (numbers: AUC seen vs unseen)", fontsize=11, pad=16)
        ax.axvline(len(order) - 1.5, color="0.6", lw=0.8, ls="--")
        ax.grid(axis="y", alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels(order, rotation=35, ha="right", fontsize=9)
    axes[0].set_ylabel("score")
    handles = [plt.Line2D([], [], color="#d63c2a", lw=6, label="training data (seen)"),
               plt.Line2D([], [], color="#2a78d6", lw=6, label="unseen data")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main():
    out = OUT / "fig3_ts"
    out.mkdir(parents=True, exist_ok=True)
    df = collect()
    df.to_csv(out / "dataset_scores.csv", index=False)
    tab = table(df)
    tab.to_csv(out / "table1.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))
    figure(df, tab, ROOT / "figures" / "5_all_models_fig3" / "fig3_ts.png")


if __name__ == "__main__":
    main()
