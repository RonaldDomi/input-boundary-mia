"""Publication- and poster-grade 300-DPI matplotlib figure pipeline for the framing-locked memorization paper.

Reads strictly from measured outputs/ (preferring Wave B health-gated 3-seed outputs when present,
falling back cleanly to Wave A + current ladder/dilution outputs) and writes PNG (300 DPI) + vector PDF to:
    figures/paper/fig1_teaser.{png,pdf}
    figures/paper/fig2_heatmap_fingerprint.{png,pdf}
    figures/paper/fig3_periodic_comb.{png,pdf}
    figures/paper/fig4_histograms_roc.{png,pdf}
    figures/paper/fig5_ladder_and_bridge.{png,pdf}
    figures/paper/fig6_released_audit.{png,pdf}

Follows docs/STYLE.md strictly:
  - Red (#C62828) = Member, Blue (#1565C0) = Non-member, nothing else.
  - Black text, clean white panels, subtle light grey grids, generous poster-readable typography.
  - Zero spaghetti: 2x3 small multiples across all 6 models grouped by input framing mechanism.

    uv run python src/make_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG_DIR = ROOT / "figures" / "paper"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Strict docs/STYLE.md palette
RED = "#C62828"        # Member
RED_FILL = "#FFCDD2"
BLUE = "#1565C0"       # Non-member
BLUE_FILL = "#BBDEFB"
DARK = "#111827"       # Black text / oracle
GREY = "#6B7280"       # Neutral / chance
LIGHT_GREY = "#E5E7EB"
GREEN = "#2E7D32"      # True value (per docs/STYLE.md)
AMBER = "#D97706"      # Accent for flipped tokens only

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D1D5DB",
    "legend.fontsize": 9.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {FIG_DIR / (name + '.png')}", flush=True)


def _roc_curve_np(m_scores, n_scores):
    """Exact ROC (fpr, tpr) without sklearn dependency."""
    m = np.asarray(m_scores, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_scores, dtype=np.float64); n = n[np.isfinite(n)]
    y = np.concatenate([np.ones(len(m)), np.zeros(len(n))])
    s = np.concatenate([m, n])
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = tp / max(len(m), 1)
    fpr = fp / max(len(n), 1)
    return np.concatenate([[0.0], fpr, [1.0]]), np.concatenate([[0.0], tpr, [1.0]])


def _auc_np(m_scores, n_scores):
    fpr, tpr = _roc_curve_np(m_scores, n_scores)
    return float(np.trapezoid(tpr, fpr))


# ==============================================================================
# FIGURE 1: PAGE-1 TEASER (1A: 3 INPUT ENCODINGS + 1B: REAL 2x3 FORECAST FILMSTRIP)
# ==============================================================================
def make_fig1():
    p = OUT / "visual_probes" / "filmstrip_examples.json"
    if not p.exists():
        print("  [skip fig1] missing", p); return
    data = json.loads(p.read_text())
    t5_ex = data["t5_bin_example"]
    c3_list = data["c3_filmstrip"]
    # Pick cleanest oscillating 2026 wave where Shift +16 snaps tightly back (e.g. taxi_30min_2026 index 6 & 7)
    m_cands = [(i, x) for i, x in enumerate(c3_list) if x["role"] == "member"]
    best_idx, ex_m = min(m_cands, key=lambda t: t[1]["shift16"]["loss"] / max(t[1]["shift1"]["loss"], 1e-6))
    ex_n = c3_list[best_idx + 1]

    fig = plt.figure(figsize=(14.5, 8.2))
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.35], hspace=0.38)

    # --- TOP ROW (1A): Three input encodings on the exact same real 2026 wave ---
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.25)

    # Panel 1A-1: Text BPE (left-prefix trim leaves target tokens identical)
    ax = fig.add_subplot(gs_top[0])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.set_title("A1. Text LLM (BPE tokens)\nLeft shift changes 0% of target IDs", pad=8)
    toks_orig = [("The", 1.1, "#E5E7EB"), ("taxi", 1.2, "#E5E7EB"), ("|", 0.35, "white"),
                 ("count", 1.65, "#F3F4F6"), ("rose", 1.3, "#F3F4F6"), ("sharply", 2.0, "#F3F4F6"), ("at", 0.9, "#F3F4F6")]
    toks_sh = [("taxi", 1.2, "#E5E7EB"), ("|", 0.35, "white"),
               ("count", 1.65, "#F3F4F6"), ("rose", 1.3, "#F3F4F6"), ("sharply", 2.0, "#F3F4F6"), ("at", 0.9, "#F3F4F6")]
    ids_tgt = ["9412", "7218", "18403", "379"]
    ax.text(0.2, 8.3, "Exact prefix + target:", fontsize=9.5, fontweight="bold", color=DARK)
    x = 0.2
    for w, dx, fc in toks_orig:
        if w == "|":
            ax.plot([x + 0.15, x + 0.15], [6.2, 7.7], color=DARK, lw=1.4, ls="--")
            x += dx; continue
        rect = mpatches.FancyBboxPatch((x, 6.4), dx - 0.12, 1.15, boxstyle="round,pad=0.06",
                                       fc=fc, ec="#6B7280", lw=0.9)
        ax.add_patch(rect)
        ax.text(x + (dx - 0.12) / 2, 6.97, w, ha="center", va="center", fontsize=9, color=DARK)
        x += dx
    # IDs under target
    x_t = 0.2 + 1.1 + 1.2 + 0.35
    for tid, (_, dx, _) in zip(ids_tgt, toks_orig[3:]):
        ax.text(x_t + (dx - 0.12) / 2, 5.75, tid, ha="center", va="center", fontsize=8, family="monospace", color=GREY)
        x_t += dx
    ax.text(0.2, 4.3, "Drop 1 left token:", fontsize=9.5, fontweight="bold", color=DARK)
    x = 0.2
    for w, dx, fc in toks_sh:
        if w == "|":
            ax.plot([x + 0.15, x + 0.15], [2.2, 3.7], color=DARK, lw=1.4, ls="--")
            x += dx; continue
        rect = mpatches.FancyBboxPatch((x, 2.4), dx - 0.12, 1.15, boxstyle="round,pad=0.06",
                                       fc=fc, ec="#6B7280", lw=0.9)
        ax.add_patch(rect)
        ax.text(x + (dx - 0.12) / 2, 2.97, w, ha="center", va="center", fontsize=9, color=DARK)
        x += dx
    x_t = 0.2 + 1.2 + 0.35
    for tid, (_, dx, _) in zip(ids_tgt, toks_sh[2:]):
        ax.text(x_t + (dx - 0.12) / 2, 1.75, tid, ha="center", va="center", fontsize=8, family="monospace", color=GREEN, fontweight="bold")
        x_t += dx
    ax.text(5.0, 0.5, "Exact same target IDs -> shift-invariant", ha="center", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F3F4F6", ec="#D1D5DB"))

    # Panel 1A-2: Binned TSFM (Chronos-T5: +0.5% scale shifts horizontal bin grid)
    ax = fig.add_subplot(gs_top[1])
    y_fut = np.asarray(t5_ex["future"][:32])
    b0 = np.asarray(t5_ex["bins_exact"][:31])
    b1 = np.asarray(t5_ex["bins_plus05pct"][:31])
    flipped = np.concatenate([[False], b0 != b1])
    t = np.arange(len(y_fut))
    # Draw subtle horizontal bin lines (exact vs +0.5% shifted)
    lo_y, hi_y = y_fut.min(), y_fut.max()
    for y_g in np.linspace(lo_y, hi_y, 9):
        ax.axhline(y_g, color="#CBD5E1", lw=0.7, ls="-", zorder=1)
        ax.axhline(y_g * 1.015, color=RED, lw=0.6, ls=":", alpha=0.55, zorder=1)
    ax.plot(t, y_fut, color=DARK, lw=1.6, zorder=3)
    ax.scatter(t[~flipped], y_fut[~flipped], color=DARK, s=20, zorder=4, label="Same bin ID")
    ax.scatter(t[flipped], y_fut[flipped], color=RED, s=34, zorder=5, label=f"Flipped bin ({t5_ex['pct_flipped']:.0f}%)")
    ax.set_title(f"A2. Binned TSFM (Chronos-T5)\n+0.5% scale flips {t5_ex['pct_flipped']:.0f}% of bin IDs", pad=8)
    ax.set_xlabel("Future step (real 2026 NYC taxi)")
    ax.set_ylabel("Raw value")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 1A-3: Patched TSFM (Chronos-3: vertical 16-step blocks break at +1, realign at +16)
    ax = fig.add_subplot(gs_top[2])
    y_wave = np.asarray(ex_m["past_last64"][-48:])
    t_w = np.arange(len(y_wave))
    for k in range(0, 48, 16):
        ax.axvspan(k, k + 16, color="#F3F4F6" if (k // 16) % 2 == 0 else "white", zorder=0)
        ax.axvline(k, color=DARK, lw=1.3, ls="-", zorder=2)
        ax.axvline(k + 3, color=RED, lw=1.1, ls="--", alpha=0.8, zorder=2)
    ax.plot(t_w, y_wave, color=DARK, lw=1.7, zorder=3)
    ax.text(8, y_wave.max() * 0.96, "Patch 1", ha="center", va="top", fontsize=8.5, color=DARK)
    ax.text(24, y_wave.max() * 0.96, "Patch 2", ha="center", va="top", fontsize=8.5, color=DARK)
    ax.text(40, y_wave.max() * 0.96, "Patch 3", ha="center", va="top", fontsize=8.5, color=DARK)
    ax.plot([], [], color=DARK, lw=1.3, label="Exact / +16 grid")
    ax.plot([], [], color=RED, lw=1.1, ls="--", label="Shifted (+1..+15)")
    ax.set_title("A3. Patched TSFM (Chronos-3, patch=16)\n+1 slices patches; +16 snaps back", pad=8)
    ax.set_xlabel("Context step (last 48 steps)")
    ax.set_ylabel("Raw value")
    ax.legend(loc="lower right", fontsize=8.5)

    # --- BOTTOM ROW (1B): 2x3 Real Chronos-3 Forecast Filmstrip ---
    gs_bot = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], hspace=0.35, wspace=0.18)
    col_specs = [
        ("shift0", "Exact Window (Shift 0)"),
        ("shift1", "Shifted +1 Step (Off-Grid)"),
        ("shift16", "Shifted +16 Steps (Re-Aligned)"),
    ]
    t_f = np.arange(64)

    for r_idx, (ex, role_label, col_main, col_fill) in enumerate([
        (ex_m, f"64-Copy MEMBER\n({ex_m['dataset']})", RED, RED_FILL),
        (ex_n, f"0-Copy NON-MEMBER\n({ex_n['dataset']})", BLUE, BLUE_FILL),
    ]):
        y_true = np.asarray(ex["future"])
        y_lo = min(y_true.min(), min(np.min(ex[k]["q10"]) for k, _ in col_specs))
        y_hi = max(y_true.max(), max(np.max(ex[k]["q90"]) for k, _ in col_specs))
        pad_y = 0.08 * max(y_hi - y_lo, 1e-3)
        l0 = ex["shift0"]["loss"]

        for c_idx, (skey, ctitle) in enumerate(col_specs):
            ax = fig.add_subplot(gs_bot[r_idx, c_idx])
            pred = ex[skey]
            ax.fill_between(t_f, pred["q10"], pred["q90"], color=col_fill, alpha=0.55, label="10%–90% pred")
            ax.plot(t_f, y_true, color=DARK, lw=1.5, label="True future")
            ax.plot(t_f, pred["q50"], color=col_main, lw=1.8, ls="--", label="Median forecast")
            ax.set_ylim(y_lo - pad_y, y_hi + pad_y)
            ax.grid(True, color=LIGHT_GREY, lw=0.6)
            if r_idx == 0:
                ax.set_title(ctitle, pad=6)
            if c_idx == 0:
                ax.set_ylabel(role_label, fontweight="bold", color=col_main, fontsize=9.8)
            if r_idx == 1:
                ax.set_xlabel("Forecast step (0–63)")

            ratio = pred["loss"] / max(l0, 1e-6)
            badge = f"Loss = {pred['loss']:.2f}" if c_idx == 0 else f"Loss = {pred['loss']:.2f} ({ratio:.1f}x)"
            ax.text(0.97, 0.94, badge, transform=ax.transAxes, ha="right", va="top",
                    fontsize=9.2, fontweight="bold", color=col_main,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col_main, lw=1.0, alpha=0.92))
            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="lower left", fontsize=8.0)

    fig.suptitle("Framing-Locked Memorization: Input Geometry (Top) & Real Chronos-3 Forecasts on 2026 Data (Bottom)",
                 fontsize=13.5, fontweight="bold", y=1.01)
    _save(fig, "fig1_teaser")


# ==============================================================================
# FIGURE 2: 2D SCALE x SHIFT FRAMING FINGERPRINT HEATMAP + FRAMETOKEN ABLATION
# ==============================================================================
def make_fig2():
    p = OUT / "visual_probes" / "heatmap_2d.csv"
    if not p.exists():
        print("  [skip fig2] missing", p); return
    df = pd.read_csv(p)
    panels = [
        ("chronos-t5-small", "Chronos-T5\n(Binned)", "Shift (steps)", "Scale offset (%)"),
        ("chronos-3-small", "Chronos-3 (p=16)\n+ FrameToken", "Shift (steps)", "Scale offset (%)"),
        ("chronos-3-small (no FrameToken)", "Chronos-3 (p=16)\nFrameToken Zeroed", "Shift (steps)", "Scale offset (%)"),
        ("timesfm-2.0", "TimesFM-2.0 (p=32)\nPure InstanceNorm", "Shift (steps)", "Scale offset (%)"),
        ("pythia-160m", "Pythia-160M\n(Text BPE)", "Prefix trim (keep tok 0)", "BPE split frac"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(16.5, 4.1), constrained_layout=True)

    im_last = None
    for ax, (mname, title, xlabel, ylabel) in zip(axes, panels):
        sub = df[df.model == mname]
        if sub.empty:
            ax.set_visible(False); continue
        y_col = "bpe_frac" if (mname == "pythia-160m" and "bpe_frac" in sub.columns and sub["bpe_frac"].notna().any()) else "scale_pct"
        piv = sub.pivot(index=y_col, columns="shift", values="ref_auc").sort_index(ascending=False)
        mat = piv.to_numpy(dtype=float)
        im_last = ax.imshow(mat, aspect="auto", cmap="Reds", vmin=0.50, vmax=1.00, interpolation="nearest")
        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5)
        if ax is axes[0] or mname == "pythia-160m":
            ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([str(int(c)) for c in piv.columns], fontsize=8.0, rotation=45)
        ax.set_yticks(range(len(piv.index)))
        if y_col == "bpe_frac":
            ax.set_yticklabels([f"{int(100*v)}%" for v in piv.index], fontsize=8.5)
        else:
            ax.set_yticklabels([f"+{v:g}%" for v in piv.index], fontsize=8.5)
        # Highlight exact patch multiples with subtle white tick markers on top
        if "p=16" in title:
            for ci, c in enumerate(piv.columns):
                if int(c) % 16 == 0:
                    ax.axvline(ci - 0.5, color="white", lw=0.8, alpha=0.7)
                    ax.axvline(ci + 0.5, color="white", lw=0.8, alpha=0.7)
        elif "p=32" in title:
            for ci, c in enumerate(piv.columns):
                if int(c) % 32 == 0:
                    ax.axvline(ci - 0.5, color="white", lw=0.8, alpha=0.7)
                    ax.axvline(ci + 0.5, color="white", lw=0.8, alpha=0.7)

    if im_last is not None:
        cbar = fig.colorbar(im_last, ax=axes, shrink=0.86, pad=0.015)
        cbar.set_label("Memorization Retention (Counterfactual Trace AUC, 0.50 = erased)", fontsize=10)
    fig.suptitle("2D Framing Fingerprints Across Paradigms: Horizontal Stripes (Binned), Vertical Barcodes (Patched), Flat (Text)",
                 fontsize=12.8, fontweight="bold")
    _save(fig, "fig2_heatmap_fingerprint")


# ==============================================================================
# FIGURE 3: 2x3 SMALL MULTIPLES ACROSS ALL 6 MODELS — PERIODIC COMB (0 -> 192)
# ==============================================================================
def _dynamic_ladder_stat(preferred_dir, fallback_dir, score_cands, stat="tpr1_mean", dose=64):
    """Dynamically fetch a 64-copy metric from report_agg.csv (always filtering arm=='exact' when present)."""
    df, _ = _load_ladder_agg(preferred_dir, fallback_dir)
    if df is None:
        return np.nan
    sub = df[df.dose == dose]
    if "arm" in sub.columns:
        ex = sub[sub.arm == "exact"]
        if not ex.empty:
            sub = ex
    for sc in (score_cands if isinstance(score_cands, (list, tuple)) else [score_cands]):
        row = sub[sub.score == sc]
        if not row.empty:
            return float(row[stat].iloc[0])
    return np.nan


def make_fig3():
    # Prefer ultra-high-res 193-step integer combs when available, else visual_probes
    p_hr = OUT / "highres_curves" / "highres_comb_0_192.csv"
    p_main = p_hr if p_hr.exists() else (OUT / "visual_probes" / "comb_0_192.csv")
    p_hr_m = OUT / "highres_curves" / "highres_comb_0_192_moirai.csv"
    p_moi = p_hr_m if p_hr_m.exists() else (OUT / "visual_probes" / "comb_0_192_moirai.csv")
    if not p_main.exists():
        print("  [skip fig3] missing", p_main); return
    dfs = [pd.read_csv(p_main)]
    if p_moi.exists():
        dfs.append(pd.read_csv(p_moi))
    # Ensure pythia-160m from visual_probes is included if highres_curves omitted text
    p_vp = OUT / "visual_probes" / "comb_0_192.csv"
    if p_main == p_hr and p_vp.exists():
        df_vp = pd.read_csv(p_vp)
        dfs.append(df_vp[df_vp.model == "pythia-160m"])
    df = pd.concat(dfs, ignore_index=True)

    # Dynamically pull gated 3-seed TPR@1%FPR badges directly from outputs/ (zero hardcoded numbers!)
    tpr_pythia = _dynamic_ladder_stat("text_control_pythia160m", "text_anchor_pythia160m", ["trim_keepbos_8", "trim_token_8"])
    tpr_t5 = _dynamic_ladder_stat("bridge_t5_3seed", "ladder_t5", ["scale_drop_2%"])
    tpr_bolt = _dynamic_ladder_stat("ladder_bolt", "ladder_bolt", ["shift_4"])
    tpr_c3 = _dynamic_ladder_stat("gated_ladder_c3", "ladder_c3", ["shift_1"])
    tpr_tfm = _dynamic_ladder_stat("gated_ladder_timesfm", "ladder_timesfm", ["shift_1"])
    tpr_moi = _dynamic_ladder_stat("gated_ladder_moirai", "ladder_moirai", ["shift_4", "shift_1"])

    def _fmt_tpr(v):
        return f"Ref-free TPR@1% = {100*v:.1f}%" if np.isfinite(v) else ""

    specs = [
        ("pythia-160m", "trim_keep_tok0", "1. Pythia-160M (Text BPE)", "Left tokens dropped (keep tok 0)", None,
         f"Flat across prefix trim\n{_fmt_tpr(tpr_pythia)}"),
        ("chronos-t5-small", "scale_pct", "2. Chronos-T5 (Binned)", "Scale offset (%)", None,
         f"V-cliff at exact scale\n{_fmt_tpr(tpr_t5)}"),
        ("chronos-bolt-small", "start_shift", "3. Chronos-Bolt (64-Step [REG] Head)", "Forecast start shift (steps)", 64,
         f"Period-64 rollout teeth\n{_fmt_tpr(tpr_bolt)}"),
        ("chronos-3-small", "start_shift", "4. Chronos-3 (Patched, p = 16)", "Forecast start shift (steps)", 16,
         f"12 crisp period-16 teeth\n{_fmt_tpr(tpr_c3)}"),
        ("timesfm-2.0", "start_shift", "5. TimesFM-2.0 (Patched, p = 32)", "Forecast start shift (steps)", 32,
         f"6 crisp period-32 teeth\n{_fmt_tpr(tpr_tfm)}"),
        ("moirai-1.1-R-base", "start_shift", "6. Moirai-1.1 (Patched, p = 32)", "Forecast start shift (steps)", 32,
         f"6 crisp period-32 teeth\n{_fmt_tpr(tpr_moi)}"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharey=True)
    for ax, (mname, knob, title, xlabel, period, badge_txt) in zip(axes.flat, specs):
        sub = df[(df.model == mname) & (df.knob == knob)].sort_values("setting")
        if sub.empty:
            ax.set_title(title + "\n(pending)"); continue
        x = sub["setting"].to_numpy()
        y_ref = sub["ref_auc"].to_numpy()

        # Subtle vertical grid at multiples of each architecture's period!
        if period is not None:
            for mult in range(0, int(x.max()) + 1, period):
                ax.axvline(mult, color="#D1D5DB", lw=0.9, ls="--", zorder=0)
        elif mname == "chronos-t5-small":
            ax.axvline(0.0, color="#D1D5DB", lw=0.9, ls="--", zorder=0)

        ax.axhline(0.50, color=GREY, lw=1.0, ls=":", zorder=1)
        ax.plot(x, y_ref, color=RED, lw=2.2, label="Memorization retained (Oracle Trace AUC)", zorder=3)

        # Mark exact period multiples with crisp red dots
        if period is not None:
            mult_mask = (x % period == 0)
            ax.scatter(x[mult_mask], y_ref[mult_mask], color=RED, s=28, edgecolors="white", lw=0.6, zorder=4)

        ax.text(0.97, 0.06, badge_txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.6, fontweight="bold", color=DARK,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D1D5DB", alpha=0.94))

        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.42, 1.04)
        ax.grid(True, axis="y", color=LIGHT_GREY, lw=0.6)
        if ax in (axes[0, 0], axes[1, 0]):
            ax.set_ylabel("Memorization Retention (Trace AUC, 0.50 = erased)")

    fig.suptitle("All Six Models Across Shift 0 -> 192: Period-16 & Period-32 Patch Combs, Period-64 [REG] Head, Scale Cliff, and Flat Text",
                 fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, "fig3_periodic_comb")


# ==============================================================================
# FIGURE 4: SELF-CALIBRATION HISTOGRAMS (4A) + LOG-LOG ROC CURVES (4B, LiRA STYLE)
# ==============================================================================
def make_fig4():
    req = {k: OUT / "visual_probes" / f"hist_roc_{k}.parquet"
           for k in ("t5", "c3", "timesfm", "moirai", "text")}
    if not req["c3"].exists() or not req["t5"].exists():
        print("  [skip fig4] missing hist_roc parquets"); return

    dfs = {k: pd.read_parquet(v) for k, v in req.items() if v.exists()}

    fig = plt.figure(figsize=(15.0, 8.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.1], hspace=0.38)

    # --- TOP ROW (4A): Member (Red) vs Non-Member (Blue) Score Histograms ---
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.24)
    hist_specs = [
        (dfs["t5"], "raw_loss", "A1. Chronos-T5: Raw Loss\n(Members & Non-Members Overlap Heavily)", "Negative NLL (Exact Window)"),
        (dfs["t5"], "framing_probe", "A2. Chronos-T5: Framing Probe (±2% Scale)\n(Non-Members Collapse Near 0)", "NLL Jump Under ±2% Scale"),
        (dfs["c3"], "framing_probe", "A3. Chronos-3: Framing Probe (+1 Shift)\n(Non-Members Collapse Near 0)", "Log-Loss Jump Under +1 Shift"),
    ]
    for ax_i, (d, col, title, xlabel) in enumerate(hist_specs):
        ax = fig.add_subplot(gs_top[ax_i])
        m = d.loc[d.is_mem, col].dropna().to_numpy()
        n = d.loc[~d.is_mem, col].dropna().to_numpy()
        lo = float(np.quantile(np.concatenate([m, n]), 0.01))
        hi = float(np.quantile(np.concatenate([m, n]), 0.99))
        bins = np.linspace(lo, hi, 32)
        ax.hist(n, bins=bins, density=True, color=BLUE, alpha=0.45, edgecolor=BLUE, lw=0.8, label="Non-member (0 copies)")
        ax.hist(m, bins=bins, density=True, color=RED, alpha=0.45, edgecolor=RED, lw=0.8, label="Member (64 copies)")
        a_val = _auc_np(m, n)
        thr = float(np.quantile(n, 0.99))
        tpr1 = float((m > thr).mean())
        ax.axvline(thr, color=DARK, lw=1.2, ls="--", label="1% FPR cutoff")
        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)
        if ax_i == 0:
            ax.set_ylabel("Density")
        ax.text(0.97, 0.94, f"AUC = {a_val:.3f}\nTPR@1% = {100*tpr1:.1f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D1D5DB"))
        if ax_i == 1:
            ax.legend(loc="upper left", fontsize=8.2)

    # --- BOTTOM ROW (4B): Log-Log ROC Curves (Carlini et al. 2022 standard) ---
    roc_panels = [
        ("t5", "B1. Chronos-T5 (Binned)"),
        ("c3", "B2. Chronos-3 (Patched p=16)"),
        ("timesfm", "B3. TimesFM-2.0 (Patched p=32)"),
        ("text", "B4. Pythia-160M (Text BPE)"),
    ]
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.22)
    for idx, (key, title) in enumerate(roc_panels):
        ax = fig.add_subplot(gs_bot[idx])
        if key not in dfs:
            ax.set_visible(False); continue
        d = dfs[key]
        is_m = d.is_mem.to_numpy()
        curves = [
            ("ref_loss", "Oracle Reference", DARK, "--", 1.7),
            ("framing_probe", "Framing Probe (Ours)", RED, "-", 2.4),
            ("minkpp", "Min-K%++", BLUE, "-.", 1.6),
            ("raw_loss", "Raw Loss", GREY, ":", 1.5),
            ("framing_probe_base", "Untouched Base Control", "#93C5FD", "--", 1.3),
        ]
        for col, lbl, clr, ls, lw in curves:
            if col not in d.columns or d[col].isna().all():
                continue
            fpr, tpr = _roc_curve_np(d.loc[is_m, col], d.loc[~is_m, col])
            ax.plot(np.maximum(fpr, 1e-3), np.maximum(tpr, 1e-3), color=clr, ls=ls, lw=lw, label=lbl)
        # Chance diagonal
        diag = np.logspace(-2.5, 0, 100)
        ax.plot(diag, diag, color="#9CA3AF", lw=0.9, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(5e-3, 1.0); ax.set_ylim(5e-3, 1.05)
        ax.set_title(title, pad=8)
        ax.set_xlabel("False Positive Rate (log)")
        if idx == 0:
            ax.set_ylabel("True Positive Rate (log)")
        ax.grid(True, which="major", color=LIGHT_GREY, lw=0.6)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Self-Calibration Without a Reference Model: Score Collapse (Top) & Log-Log ROC Curves (Bottom)",
                 fontsize=13.2, fontweight="bold", y=1.01)
    _save(fig, "fig4_histograms_roc")


# ==============================================================================
# FIGURE 5: CROSS-MODEL PAIRED SCATTER (5A) + PRETRAINING BRIDGE (5B, 5C)
# ==============================================================================
def _load_ladder_agg(preferred_dir, fallback_dir):
    for d in (preferred_dir, fallback_dir):
        p = OUT / d / "report_agg.csv"
        if p.exists():
            return pd.read_csv(p), d
    return None, None


def make_fig5():
    # Gather all 6 models' 64-copy Raw Loss vs Framing Probe TPR@1%FPR (explicitly filtering arm=='exact'!)
    ladder_specs = [
        ("Pythia-160M\n(Text)", "text_control_pythia160m", "text_anchor_pythia160m",
         ["raw_loss"], ["trim_keepbos_8", "trim_token_8"], ["trim_keepbos_8_base", "trim_token_8_base"], BLUE, "s"),
        ("Chronos-T5\n(Binned)", "bridge_t5_3seed", "ladder_t5",
         ["raw_oracle"], ["scale_drop_2%"], ["scale_drop_2%_base"], RED, "o"),
        ("Chronos-Bolt\n([REG])", "ladder_bolt", "ladder_bolt",
         ["raw_loss"], ["shift_4"], ["shift_4_base"], "#EA580C", "D"),
        ("Chronos-3\n(p=16)", "gated_ladder_c3", "ladder_c3",
         ["raw_loss"], ["shift_1"], ["shift_1_base"], RED, "^"),
        ("TimesFM-2.0\n(p=32)", "gated_ladder_timesfm", "ladder_timesfm",
         ["raw_loss"], ["shift_1"], ["shift_1_base"], RED, "v"),
        ("Moirai-1.1\n(p=32)", "gated_ladder_moirai", "ladder_moirai",
         ["raw_nll"], ["shift_4", "shift_1"], ["shift_4_base", "shift_1_base"], RED, "P"),
    ]
    pts = []
    for label, pref, fall, raw_cands, probe_cands, base_cands, clr, mk in ladder_specs:
        raw_v = _dynamic_ladder_stat(pref, fall, raw_cands, "tpr1_mean")
        prb_v = _dynamic_ladder_stat(pref, fall, probe_cands, "tpr1_mean")
        bas_v = _dynamic_ladder_stat(pref, fall, base_cands, "tpr1_mean")
        if not (np.isfinite(raw_v) and np.isfinite(prb_v)):
            continue
        pts.append(dict(
            label=label, raw_tpr=100.0 * raw_v, probe_tpr=100.0 * prb_v,
            base_tpr=100.0 * bas_v if np.isfinite(bas_v) else np.nan,
            color=clr, marker=mk,
        ))

    fig = plt.figure(figsize=(15.5, 5.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.28)

    # --- 5A: TimeCanary-style Paired Scatter (Raw Loss vs Framing Probe TPR@1%FPR) ---
    ax = fig.add_subplot(gs[0])
    ax.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1.1, label="Equal performance (y = x)")
    ax.fill_between([0, 100], [0, 100], [100, 100], color="#FEF2F2", alpha=0.45)
    offsets = {
        "Pythia-160M\n(Text)": (-12, 16),
        "Chronos-T5\n(Binned)": (8, -6),
        "Chronos-Bolt\n([REG])": (-4, 12),
        "Chronos-3\n(p=16)": (-26, -26),
        "TimesFM-2.0\n(p=32)": (8, -10),
        "Moirai-1.1\n(p=32)": (9, -4),
    }
    for pt in pts:
        ax.scatter(pt["raw_tpr"], pt["probe_tpr"], color=pt["color"], marker=pt["marker"],
                   s=105, edgecolors="white", lw=1.0, zorder=5)
        dx, dy = offsets.get(pt["label"], (6, 4))
        ax.annotate(pt["label"], (pt["raw_tpr"], pt["probe_tpr"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.6, fontweight="bold", color=DARK)
        if np.isfinite(pt["base_tpr"]):
            ax.scatter(1.0, pt["base_tpr"], color=BLUE, marker="x", s=45, alpha=0.7, zorder=4)
    ax.scatter([], [], color=BLUE, marker="x", s=45, label="Untouched base controls (~1%)")
    ax.set_xlim(-3, 105); ax.set_ylim(-3, 108)
    ax.set_xlabel("Raw Loss TPR @ 1% FPR (%)")
    ax.set_ylabel("Framing Probe TPR @ 1% FPR (%)")
    ax.set_title("A. Reference-Free Gain Across All 6 Models", pad=8)
    ax.grid(True, color=LIGHT_GREY, lw=0.7)
    ax.legend(loc="lower right", fontsize=8.2)

    # --- 5B & 5C: Separate Pretraining Bridge Panels (Chronos-3 & Chronos-T5) ---
    bridge_specs = [
        (gs[1], "bridge_c3_3seed", "dilution_c3", "B. Pretraining Bridge: Chronos-3 (p=16)",
         "trace_logratio", "shift_1",
         [("exact", "Exact\nWindows"), ("patch_aligned_crop", "Patch-Aligned\nCrop"),
          ("crop", "Random\nCrop"), ("tsmixup", "TSMixup"), ("dilution_5pct", "5% Batch\nDilution")]),
        (gs[2], "bridge_t5_3seed", "dilution_t5", "C. Pretraining Bridge: Chronos-T5 (Binned)",
         "trace_oracle_ref", "scale_drop_2%",
         [("exact", "Exact\nWindows"), ("scale_jitter", "±2% Scale\nJitter"),
          ("crop", "Random\nCrop"), ("tsmixup", "TSMixup"), ("dilution_5pct", "5% Batch\nDilution")]),
    ]
    for gspec, pref, fall, title, trace_col, probe_col, arm_order in bridge_specs:
        ax = fig.add_subplot(gspec)
        df_b, _ = _load_ladder_agg(pref, fall)
        if df_b is None:
            ax.set_title(title + "\n(pending)"); continue
        d64 = df_b[df_b.dose == 64]
        x_pos = np.arange(len(arm_order))
        w = 0.36
        tr_vals, tr_sds, pr_vals, pr_sds = [], [], [], []
        for arm_k, _ in arm_order:
            cand_arms = ["dilution_5pct_full", "dilution_5pct"] if arm_k == "dilution_5pct" else [arm_k]
            r_tr = d64[(d64.arm.isin(cand_arms)) & (d64.score == trace_col)]
            r_pr = d64[(d64.arm.isin(cand_arms)) & (d64.score == probe_col)]
            tr_vals.append(float(r_tr.auc_mean.iloc[0]) if not r_tr.empty else np.nan)
            tr_sds.append(float(r_tr.auc_sd.iloc[0]) if (not r_tr.empty and np.isfinite(r_tr.auc_sd.iloc[0])) else 0.0)
            pr_vals.append(float(r_pr.auc_mean.iloc[0]) if not r_pr.empty else np.nan)
            pr_sds.append(float(r_pr.auc_sd.iloc[0]) if (not r_pr.empty and np.isfinite(r_pr.auc_sd.iloc[0])) else 0.0)
        ax.axhline(0.50, color=GREY, lw=1.0, ls="--", zorder=0)
        ax.bar(x_pos - w / 2, tr_vals, w, yerr=tr_sds, capsize=3, color="#374151", label="Counterfactual Trace (Oracle)", zorder=3)
        ax.bar(x_pos + w / 2, pr_vals, w, yerr=pr_sds, capsize=3, color=RED, label="Framing-Shift Probe (Ref-Free)", zorder=3)
        for xi, tv, tsd, pv, psd in zip(x_pos, tr_vals, tr_sds, pr_vals, pr_sds):
            if np.isfinite(tv):
                ax.text(xi - w / 2, tv + tsd + 0.014, f"{tv:.2f}", ha="center", va="bottom", fontsize=7.8, color=DARK)
            if np.isfinite(pv):
                ax.text(xi + w / 2, pv + psd + 0.014, f"{pv:.2f}", ha="center", va="bottom", fontsize=7.8, color=RED, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=8.4)
        ax.set_ylim(0.40, 1.19)
        ax.set_ylabel("AUC (64 copies; 0.50 = chance)")
        ax.set_title(title, pad=8)
        ax.grid(True, axis="y", color=LIGHT_GREY, lw=0.6)
        ax.legend(loc="upper right", fontsize=8.0, ncol=1)

    fig.suptitle("Cross-Model Reference-Free Gains & Why Pretraining Recipes Erase Framing-Locked Memory",
                 fontsize=13.0, fontweight="bold", y=1.02)
    _save(fig, "fig5_ladder_and_bridge")


# ==============================================================================
# FIGURE 6: SECTION 2 CONFOUND COLLAPSE (6A) + SECTION 6 FOREST PLOT (6B)
# ==============================================================================
def make_fig6():
    p_m = OUT / "released_audit_v2" / "summary_main.csv"
    p_moi = OUT / "released_audit_v2" / "summary_moirai.csv"
    if not p_m.exists():
        print("  [skip fig6] missing", p_m); return
    dfs = [pd.read_csv(p_m)]
    if p_moi.exists():
        dfs.append(pd.read_csv(p_moi))
    df = pd.concat(dfs, ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.42})

    # --- 6A: Section 2 Confound Collapse Across ALL 5 Released Model Families + Synth Control ---
    sec2_models = [
        ("chronos-t5-small", "Chronos-T5-small\n(Binned)"),
        ("chronos-bolt-base", "Chronos-Bolt-base\n([REG])"),
        ("chronos-3-large", "Chronos-3-large\n(Patch p=16)"),
        ("timesfm-2.0-500m", "TimesFM-2.0-500m\n(Patch p=32)"),
        ("moirai-1.1-R-base", "Moirai-1.1-R-base\n(Patch p=32)"),
        ("chronos-2-synth", "Chronos-2-Synth\n(0% real data!)"),
    ]
    y_pos = np.arange(len(sec2_models))[::-1]
    ax1.axvspan(0.45, 0.55, color="#F3F4F6", zorder=0, label="Chance band (0.50 ± 0.05)")
    ax1.axvline(0.50, color=GREY, ls="--", lw=1.0, zorder=1)

    for yi, (mkey, mlabel) in zip(y_pos, sec2_models):
        sub_cal = df[(df.model == mkey) & (df.score == "snaive_cal")]
        sub_pr = df[(df.model == mkey) & (df.score == "framing_probe")]
        v_neg = sub_cal[sub_cal.split == "nonmem_vs_nonmem"]["auc"]
        v_tw_cal = sub_cal[sub_cal.split == "twins_matched"]["auc"]
        v_tw_pr = sub_pr[sub_pr.split == "twins_matched"]["auc"]
        if not v_neg.empty and not v_tw_pr.empty:
            ax1.plot([float(v_tw_pr.iloc[0]), float(v_neg.iloc[0])], [yi, yi], color="#9CA3AF", lw=2.0, zorder=2)
        if not v_neg.empty:
            ax1.scatter(float(v_neg.iloc[0]), yi, color=AMBER, marker="D", s=90, zorder=4,
                        label="Two Unseen 2026 Sets (False Alarm!)" if yi == y_pos[0] else None)
        if not v_tw_cal.empty:
            ax1.scatter(float(v_tw_cal.iloc[0]), yi, color=GREY, marker="o", s=70, zorder=3,
                        label="Matched 2026 Twins (Calibrated Loss)" if yi == y_pos[0] else None)
        if not v_tw_pr.empty:
            ax1.scatter(float(v_tw_pr.iloc[0]), yi, color=BLUE, marker="s", s=85, zorder=5,
                        label="Matched 2026 Twins (Framing Probe)" if yi == y_pos[0] else None)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in sec2_models], fontsize=9.2)
    ax1.set_xlim(0.40, 0.88)
    ax1.set_xlabel("AUC (0.50 = coin flip)")
    ax1.set_title("A. Standard Losses Fire on Two Unseen 2026 Sets (Even 0%-Real Synth)", pad=10)
    ax1.grid(True, axis="x", color=LIGHT_GREY, lw=0.6)
    ax1.legend(loc="lower right", fontsize=7.8)

    # --- 6B: Section 6 Clean Forest Plot of Framing Probes on All 7 Released TSFMs ---
    # Dynamically fetch matched-probe planted positive controls directly from outputs/ (zero hardcoding!)
    pos_ctrl_map = {
        "chronos-t5-small": _dynamic_ladder_stat("bridge_t5_3seed", "ladder_t5", ["scale_drop_2%"], "auc_mean"),
        "chronos-bolt-base": _dynamic_ladder_stat("ladder_bolt", "ladder_bolt", ["shift_8", "shift_4"], "auc_mean"),
        "chronos-3-large": _dynamic_ladder_stat("gated_ladder_c3", "ladder_c3", ["sawtooth_8_vs_16"], "auc_mean"),
        "timesfm-2.0-500m": _dynamic_ladder_stat("gated_ladder_timesfm", "ladder_timesfm", ["sawtooth_16_vs_32"], "auc_mean"),
        "moirai-1.1-R-base": _dynamic_ladder_stat("gated_ladder_moirai", "ladder_moirai", ["sawtooth_16_vs_32"], "auc_mean"),
    }
    sec6_models = [
        ("chronos-t5-small", "Chronos-T5-small"),
        ("chronos-t5-large", "Chronos-T5-large"),
        ("chronos-bolt-base", "Chronos-Bolt-base"),
        ("chronos-3-large", "Chronos-3-large"),
        ("timesfm-2.0-500m", "TimesFM-2.0-500m"),
        ("moirai-1.1-R-base", "Moirai-1.1-R-base"),
        ("chronos-2-synth", "Chronos-2-Synth\n(0% real data)"),
    ]
    y6 = np.arange(len(sec6_models))[::-1]
    ax2.axvspan(0.45, 0.55, color="#F3F4F6", zorder=0)
    ax2.axvline(0.50, color=GREY, ls="--", lw=1.0, zorder=1)

    for yi, (mkey, mlabel) in zip(y6, sec6_models):
        sub = df[(df.model == mkey) & (df.split == "twins_matched") & (df.score == "framing_probe")]
        if not sub.empty:
            pt = float(sub["auc_pooled"].iloc[0] if "auc_pooled" in sub.columns else sub["auc"].iloc[0])
            lo = float(sub.ci_lo.iloc[0])
            hi = float(sub.ci_hi.iloc[0])
            clr = GREY if "Synth" in mlabel else BLUE
            ax2.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]],
                         fmt="o", color=clr, ecolor=clr, elinewidth=2.0, capsize=4, markersize=7.5, zorder=4,
                         label="Released Model on 2026 Twins (Pooled ±95% DeLong CI)" if yi == y6[0] else None)
            ax2.text(hi + 0.015, yi, f"{pt:.3f}", va="center", ha="left", fontsize=8.5, color=DARK)
        pos_ctrl = pos_ctrl_map.get(mkey, np.nan)
        if np.isfinite(pos_ctrl):
            ax2.scatter(pos_ctrl, yi, color=RED, marker="*", s=160, zorder=5,
                        label="Planted Positive Control (64 copies, matching probe)" if yi == y6[0] else None)
    ax2.set_yticks(y6)
    ax2.set_yticklabels([lbl for _, lbl in sec6_models], fontsize=9.5)
    ax2.set_xlim(0.38, 1.05)
    ax2.set_xlabel("Validated Framing-Shift Probe AUC (0.50 = chance)")
    ax2.set_title("B. Zero Framing-Locked Memorization Detected in Released TSFMs", pad=10)
    ax2.set_ylim(-0.75, len(sec6_models) - 0.35)
    ax2.grid(True, axis="x", color=LIGHT_GREY, lw=0.6)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    fig.suptitle("Released-Model Audits: Confound Collapse (Left) & Clean Positive-Control Framing Audit (Right)",
                 fontsize=13.0, fontweight="bold", y=1.02)
    _save(fig, "fig6_released_audit")


def main():
    print("Rendering publication-grade 300-DPI figures to", FIG_DIR, flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Done rendering figures.", flush=True)


if __name__ == "__main__":
    main()
