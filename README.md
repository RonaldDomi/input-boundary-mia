# codec-ts — Framing-Locked Memorization in Continuous Foundation Models

Master's thesis (Ronald Domi, UZH / ETH Agentic Systems Lab).
**Core law:** Memorization in foundation models lives in input-encoding coordinates, not abstract semantic space — shift-invariant in discrete-token text, but locked to per-window scale, patch phase, and auxiliary scale tokens in dense continuous generative models (time-series foundation models and masked vision autoencoders).

<p align="center">
  <img src="figures/repo/hero_discovery.png" alt="1D Time-Series Patch Comb, Theorem 2 Dirichlet Re-Bounce, and 2D ViT-MAE Checkerboard" width="100%" />
</p>

## Quickstart & Setup

```bash
# 1. Install main Python 3.12 environment (pinned via uv.lock)
uv sync --frozen

# 2. Optional: install separate Moirai-1.1 environment (uni2ts pins numpy 1.26)
uv sync --project envs/uni2ts --frozen

# 3. Run the 2-second CPU sanity suite (11 regression tests)
make test

# 4. Pre-fetch Hugging Face weights/datasets and build the unseen 2026 series (online once)
uv run python src/prefetch.py
uv run python src/fetch_data.py

# 5. Recompute DeLong CIs / cluster bootstraps and regenerate all 300-DPI figures locally
make verify && make figures
```

> **Offline execution:** Every `jobs/*.sh` sets `HF_HUB_OFFLINE=1` for reproducibility after running step 4. Full GPU waves target a single 96 GB GPU (`cuda:0`); most single jobs complete in 15–90 min (13-size scaling laws take ~5.5 h).

## Start Here (Single Source of Truth)

- **[`docs/paper-blueprint.html`](docs/paper-blueprint.html)** — **P0 Master Draft.** Contains the Priority File Index, five citable claims, lean 8-page paper spine, all six 300-DPI figures, formal Theorems 1–3 with proofs, novelty defense, and live experiment table.
- **[`docs/knowledge-base.html`](docs/knowledge-base.html)** — all read literature cards.
- **[`docs/presentation.html`](docs/presentation.html)** — slide deck (`docs/STYLE.md` holds visual/colour rules).
- **[`GEMINI.md`](GEMINI.md)** — project conventions, wording rules, and `wurm` cluster sync commands (`wpush` / `wpull` / `ws`).

---

## How Experiments and Jobs Work

<p align="center">
  <img src="figures/repo/repo_architecture.png" alt="Reproducible 4-Step Pipeline and Repository Folder Map" width="100%" />
</p>

1. **`configs/<name>.json` & `jobs/<name>.sh`** — Tracked JSON configs (`seeds`, `arms`, `lr_grid`, `effective_batch_size`, `tag`) paired with thin portable cluster wrappers submitted via `wrun submit --gpus 1 --time H:MM jobs/<name>.sh`. Because `wrun` passes no CLI args or environment variables, each `.sh` sets `HF_HUB_OFFLINE=1`, `TORCH_DISABLE_NATIVE_JIT=1`, and output paths, then invokes `uv run python src/<script>.py` (or `envs/uni2ts/.venv/bin/python` for Moirai).
2. **`src/run_<name>.py`** — Self-contained experiment script. Imports shared helpers (`src/framing_pool.py`, `src/eval_utils.py`, `src/labels.py`, `src/text_utils.py`, `src/ts_data.py`), runs GPU training/scoring, and writes tabular results plus a `run-*.json` provenance record (`src/run_record.py`).
3. **`outputs/<name>/`** — Immutable job outputs (`*.csv`, `*.parquet`, `report.txt`, `run-*.json`). All paper numbers come strictly from `outputs/`. Raw `logprobs/` and model checkpoints stay excluded from git.
4. **`src/stats_repair.py`, `src/make_figures.py`, `src/make_repo_visuals.py`** — Pure local CPU scripts that compute exact DeLong CIs, cluster bootstraps, and 95%-power bounds (`outputs/stats_repair_summary.txt`) and render all 300-DPI plots (`figures/paper/` and `figures/repo/`) with zero hardcoded numbers.

---

## Paper Figures Preview (`figures/paper/`)

| Input Geometry & Real Forecasts ([`fig1`](figures/paper/fig1_teaser.png)) | All 6 Models Across Shift 0→192 ([`fig3`](figures/paper/fig3_periodic_comb.png)) |
|---|---|
| ![Fig 1 Teaser](figures/paper/fig1_teaser.png) | ![Fig 3 Periodic Comb](figures/paper/fig3_periodic_comb.png) |
| **Reference-Free Gains & Pretraining Bridge ([`fig5`](figures/paper/fig5_ladder_and_bridge.png))** | **Clean Per-Model Released Audits ([`fig6`](figures/paper/fig6_released_audit.png))** |
| ![Fig 5 Ladder and Bridge](figures/paper/fig5_ladder_and_bridge.png) | ![Fig 6 Released Audit](figures/paper/fig6_released_audit.png) |

---

## Reproduction Map (Paper Section → Job → Script → Output)

| Paper Section / Artifact | Cluster Job (`jobs/`) | Script (`src/`) | Output (`outputs/`) |
|---|---|---|---|
| **Sec. 2 & 6 · Released Audits (7 TSFMs + Blind Spots)** | `fix_released_and_blindspots.sh` | `run_released_audit_v2.py`, `run_released_audit_moirai.py`, `run_theory_and_blindspots.py` | `released_audit_v2/`, `theory_and_blindspots/` |
| **Sec. 3 · Visual Probes, 0→192 Comb & FrameToken** | `visual_probes.sh`, `wave_e_highres_curves.sh` | `run_visual_probes.py`, `run_highres_curves.py` (+ `_moirai.py`) | `visual_probes/`, `highres_curves/` |
| **Sec. 3 · Theorem 2 Dirichlet Crop-Width Sweep** | `wave_f_theory_and_blindspots.sh` | `run_theory_and_blindspots.py` | `theory_and_blindspots/` |
| **Sec. 4 · Gated 3-Seed TSFM Ladder & Bridges** | `wave_b_gpu0.sh`, `wave_b_gpu1.sh` | `run_framing_tsfm.py`, `run_framing_moirai.py` | `gated_ladder_*`, `bridge_*_3seed/` |
| **Sec. 4 · Text Controls (Pythia-160M/410M, Qwen2.5)** | `wave_b_gpu1.sh`, `fix_text_and_vitcls.sh` | `run_text_clean.py` | `text_control_pythia160m/`, `text_control_*_clean/` |
| **Sec. 4 · Cross-Modal Vision (`ViT-MAE` vs. `ViT-cls`)** | `wave_d_cross_modal.sh`, `wave_e_cross_modal_deep.sh`, `fix_text_and_vitcls.sh` | `run_cross_modal_vision_audio.py`, `run_cross_modal_deep.py` | `cross_modal/`, `cross_modal_deep/` |
| **Sec. 4 · Phase-Blind `FFT @ 1/P` & Align-Then-Attack** | `wave_d_spectral_audit.sh`, `fix_mech_and_align.sh` | `run_spectral_audit.py`, `run_align_then_attack.py` | `spectral_audit/`, `align_then_attack/` |
| **Sec. 5 · From-Scratch 19M (Patched & Binned)** | `wave_c_patched.sh`, `wave_c_binned.sh` | `run_from_scratch.py` | `from_scratch/{patched,binned}/` |
| **Sec. 5 · Combined Recipe + Multi-Phase Ensemble** | `fix_combined_recipe.sh` | `run_combined_recipe.py` | `combined_recipe_clean/` |
| **Sec. 5 · 180× Scaling Laws (8.4M → 1.51B)** | `fix_scaling_laws.sh`, `wave_e_scaling_laws.sh` | `run_scaling_laws.py`, `run_scaling_laws_moirai.py` | `scaling_laws_clean/`, `scaling_laws/` |
| **App. B–D · Layer Comb, LoRA, Conv-Stem & Shift Shield** | `wave_d_mech_security.sh`, `fix_mech_and_align.sh` | `run_mech_and_security.py` | `mech_and_security/` |
| **CPU Stats & Figures** | *(local CPU)* | `stats_repair.py`, `make_figures.py`, `make_repo_visuals.py` | `outputs/stats_repair_summary.txt`, `figures/{paper,repo}/` |

---

## Sanity Checks & Directory Layout

Run the fast (~2s) CPU test suite after any code edit:

```bash
uv run python tests/test_sanity.py
```

- `src/` — Active paper scripts and shared modules only (33 files; zero dead exploration scripts or legacy imports).
- `jobs/` — Active portable cluster job wrappers only (17 `.sh` files).
- `configs/` — Tracked JSON experiment configs only (12 `.json` files, schema-checked by `tests/test_sanity.py`).
- `tests/` — Fast CPU sanity test suite guarding split hygiene, `cosine_lr` monotonicity, finite-mask normalization, per-model labels, step matching, config schemas, DeLong stats, and dynamic figure loading.
- `scripts/` — Cluster helper (`gpu4_dispatcher.sh`, enforces a strict `<= 4` GPU cap on the shared 7-GPU node).
- `metadata/` — Per-model documented training-corpus ground truth (`model_labels.csv`).
- `legacy/` — Superseded Sep–Dec exploration scripts (`legacy/src/`), old jobs (`legacy/jobs/`), and early HTML dumps (`legacy/root_html/`), preserved untouched for history and git provenance.
- `docs/` — Master blueprint (`paper-blueprint.html`), knowledge base, talk deck, and `docs/STYLE.md`.
