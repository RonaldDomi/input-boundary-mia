"""Generate clean repository visuals for README.md (figures/repo/).

Produces two data-driven figures matching docs/STYLE.md:
  1. figures/repo/hero_discovery.png   — 3-panel hero banner:
       (A) 193-step Chronos-3 patch-16 comb vs flat Pythia-160M text
       (B) Theorem 2 Dirichlet crop-width re-bounce (W=1..64, empirical vs theory)
       (C) Cross-modal ViT-MAE 25x25 2D pixel-shift checkerboard (p=16)
  2. figures/repo/repo_architecture.png — Clean Bell-Labs pipeline & layout diagram.

    uv run python src/make_repo_visuals.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
REPO_FIG = ROOT / "figures" / "repo"
REPO_FIG.mkdir(parents=True, exist_ok=True)

RED = "#DC2626"
BLUE = "#2563EB"
ACCENT = "#1A6FB5"
DARK = "#111827"
GREY = "#5F666E"
BORDER = "#CBD5E1"
BG_BOX = "#F8FAFC"
LIGHT_GRID = "#E5E7EB"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def make_hero_discovery():
    p_hr = OUT / "highres_curves" / "highres_comb_0_192.csv"
    p_vp = OUT / "visual_probes" / "comb_0_192.csv"
    p_dir = OUT / "theory_and_blindspots" / "dirichlet_crop_width_sweep.csv"
    p_2d = OUT / "cross_modal_deep" / "vit_mae_2d_checkerboard.csv"

    df_hr = pd.read_csv(p_hr) if p_hr.exists() else pd.read_csv(p_vp)
    df_vp = pd.read_csv(p_vp)
    df_dir = pd.read_csv(p_dir)
    df_2d = pd.read_csv(p_2d)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), gridspec_kw={"width_ratios": [1.18, 1.15, 1.05], "wspace": 0.30})

    # --- Panel A: 1D Time-Series Comb (Chronos-3 p=16) vs Shift-Invariant Text (Pythia-160M) ---
    ax = axes[0]
    c3 = df_hr[(df_hr.model == "chronos-3-small") & (df_hr.knob == "start_shift")].sort_values("setting")
    tx = df_vp[(df_vp.model == "pythia-160m") & (df_vp.knob == "trim_keep_tok0")].sort_values("setting")
    for mult in range(0, 193, 16):
        ax.axvline(mult, color="#E5E7EB", lw=0.8, ls="--", zorder=0)
    ax.axhline(0.50, color=GREY, lw=0.9, ls=":", zorder=1)
    ax.plot(tx["setting"], tx["ref_auc"], color=BLUE, lw=2.0, ls="--", label="Pythia-160M (Text BPE, flat)", zorder=3)
    ax.plot(c3["setting"], c3["ref_auc"], color=RED, lw=1.9, label="Chronos-3 (Patched p=16)", zorder=4)
    mm = (c3["setting"] % 16 == 0)
    ax.scatter(c3.loc[mm, "setting"], c3.loc[mm, "ref_auc"], color=RED, s=22, edgecolors="white", lw=0.5, zorder=5)
    ax.set_xlim(-3, 195); ax.set_ylim(0.44, 1.04)
    ax.set_xlabel("Input boundary shift (steps / left tokens)")
    ax.set_ylabel("Memorization retention (Trace AUC, 0.50 = erased)")
    ax.set_title("A. 1D Time-Series Patch Comb vs. Flat Text", fontsize=11.0, fontweight="bold", pad=8)
    ax.grid(True, axis="y", color=LIGHT_GRID, lw=0.6)
    ax.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white", edgecolor=BORDER)

    # --- Panel B: Theorem 2 Dirichlet Crop-Width Re-Bounce (W = 1..64) ---
    ax = axes[1]
    w_dense = np.linspace(1, 64, 400)
    # Continuous Dirichlet envelope |sin(pi W / 16) / (W sin(pi / 16))|
    dir_dense = np.abs(np.sin(np.pi * w_dense / 16.0) / (w_dense * np.sin(np.pi / 16.0)))
    # Map analytical envelope onto [0.50, 0.98] for clean visual overlay against sawtooth AUC
    ax.axhline(0.50, color=GREY, lw=0.9, ls=":", zorder=1)
    for mult in (16, 32, 48, 64):
        ax.axvline(mult, color="#E5E7EB", lw=0.9, ls="--", zorder=0)

    ax.plot(w_dense, 0.50 + 0.48 * dir_dense, color=DARK, lw=1.6, ls="--",
            label="Theorem 2 Dirichlet kernel $|A_1(W)|$", zorder=2)
    ax.plot(df_dir["crop_width_W"], df_dir["sawtooth_auc"], color=RED, lw=2.1, marker="o", ms=5.5,
            markeredgecolor="white", markeredgewidth=0.6, label="Empirical sawtooth AUC (Chronos-3)", zorder=4)
    ax.plot(df_dir["crop_width_W"], df_dir["oracle_auc"], color="#9CA3AF", lw=1.4, ls="-.",
            label="Oracle counterfactual trace (still >0.85)", zorder=3)

    # Annotate exact zero at W=16 and re-bounce at W=24
    row16 = df_dir[df_dir.crop_width_W == 16].iloc[0]
    row24 = df_dir[df_dir.crop_width_W == 24].iloc[0]
    ax.annotate(f"Exact zero\nW=16 ({row16.sawtooth_auc:.2f})", xy=(16, row16.sawtooth_auc), xytext=(15.5, 0.77),
                ha="left", fontsize=7.9, fontweight="bold", color=DARK,
                arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9))
    ax.annotate(f"Re-bounce\nW=24 ({row24.sawtooth_auc:.2f})", xy=(24, row24.sawtooth_auc), xytext=(29.5, 0.67),
                fontsize=8.0, fontweight="bold", color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))

    ax.set_xlim(0, 66); ax.set_ylim(0.42, 1.04)
    ax.set_xticks([1, 8, 16, 24, 32, 48, 64])
    ax.set_xlabel("Training crop width W (steps, P = 16)")
    ax.set_ylabel("AUC (0.50 = chance)")
    ax.set_title("B. Theorem 2: Dirichlet Zero & Re-Bounce", fontsize=11.0, fontweight="bold", pad=8)
    ax.grid(True, axis="y", color=LIGHT_GRID, lw=0.6)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=BORDER)

    # --- Panel C: Cross-Modal Vision ViT-MAE 25x25 2D Checkerboard (p=16) ---
    ax = axes[2]
    fc = df_2d[df_2d.arm == "fixed_crop"] if "arm" in df_2d.columns else df_2d
    piv = fc.pivot(index="dy", columns="dx", values="ref_auc").sort_index(ascending=True)
    im = ax.imshow(piv.to_numpy(), origin="lower", cmap="Reds", vmin=0.55, vmax=0.90, aspect="equal", interpolation="nearest")
    ticks_px = [0, 16, 32, 48]
    cols = list(piv.columns)
    rows = list(piv.index)
    xt = [cols.index(v) for v in ticks_px if v in cols]
    yt = [rows.index(v) for v in ticks_px if v in rows]
    ax.set_xticks(xt); ax.set_xticklabels([str(cols[i]) for i in xt])
    ax.set_yticks(yt); ax.set_yticklabels([str(rows[i]) for i in yt])
    ax.set_xlabel("Horizontal shift dx (pixels, p = 16)")
    ax.set_ylabel("Vertical shift dy (pixels, p = 16)")
    ax.set_title("C. Cross-Modal 2D Lock: ViT-MAE (p=16)", fontsize=11.0, fontweight="bold", pad=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Trace AUC (0.50 = erased)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)

    fig.suptitle("Framing-Locked Memorization in Continuous Foundation Models: 1D Comb, Dirichlet Theory, and 2D Vision Lock",
                 fontsize=12.4, fontweight="bold", y=1.01, color=DARK)
    fig.savefig(REPO_FIG / "hero_discovery.png", dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {REPO_FIG / 'hero_discovery.png'}")


def make_repo_architecture():
    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Title
    ax.text(7.25, 5.05, "Reproducible Experiment Pipeline & Repository Structure",
            ha="center", va="center", fontsize=14.0, fontweight="bold", color=DARK)

    # --- Top Band: 4-Step Pipeline (Uniform widths, straight horizontal arrows) ---
    ax.text(0.45, 4.45, "PIPELINE", ha="left", va="center", fontsize=9.0, fontweight="bold", color=GREY)
    boxes = [
        (0.45, 3.05, 2.95, 1.15, BG_BOX, BORDER, "1. Config & Wrapper",
         "configs/*.json (12)\njobs/*.sh (17)\nOffline + portable paths"),
        (4.00, 3.05, 2.95, 1.15, "#EFF6FF", ACCENT, "2. GPU Experiment",
         "src/run_*.py (20)\nShared framing_pool.py,\neval_utils.py, labels.py"),
        (7.55, 3.05, 2.95, 1.15, BG_BOX, BORDER, "3. Immutable Outputs",
         "outputs/<name>/\nCSVs, parquets, report.txt\n+ run-*.json provenance"),
        (11.10, 3.05, 2.95, 1.15, BG_BOX, BORDER, "4. CPU Stats & Plots",
         "stats_repair.py (DeLong)\nmake_figures.py (300 DPI)\n-> figures/paper/"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                       facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        t_col = ACCENT if ec == ACCENT else DARK
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=t_col)
        ax.text(x + w / 2, y + 0.42, body, ha="center", va="center", fontsize=8.4, color="#374151", linespacing=1.35)

    for x_start in (3.46, 7.01, 10.56):
        ax.annotate("", xy=(x_start + 0.48, 3.62), xytext=(x_start, 3.62),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=DARK, lw=1.6))

    # --- Divider ---
    ax.plot([0.45, 14.05], [2.62, 2.62], color=LIGHT_GRID, lw=1.1)
    ax.text(0.45, 2.30, "FOLDER MAP", ha="left", va="center", fontsize=9.0, fontweight="bold", color=GREY)

    # --- Bottom Band: 3 Equal Columns ---
    cols = [
        (0.45, 0.35, 4.25, 1.72, "Active Code & Guardrails",
         "src/      33 active scripts & shared libs\n"
         "jobs/     17 portable cluster wrappers\n"
         "configs/  12 schema-checked JSON configs\n"
         "tests/    11 fast CPU sanity tests (~2s)"),
        (5.12, 0.35, 4.25, 1.72, "Data, Labels & Verified Results",
         "metadata/ model_labels.csv (per-model truth)\n"
         "outputs/  immutable CSVs & run-*.json\n"
         "figures/  paper/ (6x 300-DPI) & repo/\n"
         "scripts/  gpu4_dispatcher.sh (<=4 GPU cap)"),
        (9.80, 0.35, 4.25, 1.72, "Draft & Archived History",
         "docs/paper-blueprint.html  P0 master draft\n"
         "docs/knowledge-base.html   literature cards\n"
         "docs/STYLE.md              visual standards\n"
         "legacy/                    retired Sep-Dec code"),
    ]
    for x, y, w, h, title, body in cols:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                       facecolor="white", edgecolor=BORDER, linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + 0.18, y + h - 0.25, title, ha="left", va="center", fontsize=9.8, fontweight="bold", color=DARK)
        ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.44, y + h - 0.44], color=LIGHT_GRID, lw=0.9)
        ax.text(x + 0.18, y + 0.64, body, ha="left", va="center", fontsize=8.1,
                family="monospace", color="#374151", linespacing=1.45)

    fig.savefig(REPO_FIG / "repo_architecture.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {REPO_FIG / 'repo_architecture.png'}")


if __name__ == "__main__":
    print("Rendering repository visuals to", REPO_FIG, flush=True)
    make_hero_discovery()
    make_repo_architecture()
    print("Done.")
