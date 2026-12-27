# codec-ts — notes for agents

Master's thesis project (Ronald, UZH, in the Agentic Systems Lab at ETH). **Thesis question:** at equal, known exposure, does a time-series foundation model leave a weaker membership trace than a text model, and how much of any difference comes from exposure dilution, storage per exposure, or the attack's readout? The project started as an adaptation of CoDeC (Zawalski et al., NVIDIA, arXiv 2510.27055, `docs/CoDeC.pdf`) to time-series models. Part 1 audited released models (Chronos-T5) and showed that unmatched dataset comparisons measure kinds of data rather than window membership; Part 2 uses known-exposure planting (G1/G2/Chronos-3 P1) to compare modalities directly. Strategy notes live outside the repo in `~/Library/CloudStorage/GoogleDrive-ronalddomi4@gmail.com/My Drive/Thesis/01_Strategy/` (`brain_topic.md`); read them only when asked.

Where things are (**read P0 first; ignore P3 unless asked for history**):
- **P0 (Primary Source of Truth):** **`docs/paper-blueprint.html`** — contains the **Priority File & Artifact Index** at the top, full paper spine, five citable claims, all six 300-DPI figures (`figures/paper/` via `src/make_figures.py`), formal theory & proofs, novelty defense, and live 4-GPU workbench (`scripts/gpu4_dispatcher.sh`). Always read its Priority Index first to find active scripts, jobs, outputs, and audit reports.
- **P1/P2 (Supporting Active Docs):** `docs/STYLE.md` (visual rules), `docs/knowledge-base.html` (every paper read), `docs/presentation.html` (the talk), `docs/missing-counterparts.md` (gap tracker), `outputs/stats_repair_summary.txt` (verified DeLong SEs & power bounds).
- **P3 (Superseded / History Only — lower priority):** `docs/positioning.html`, `docs/review-icml2027.html`, `docs/c3-plan.md`, `docs/checks-plan.md`, `docs/literature-review*.html`, `docs/architecture-transfer.html`, `docs/open-questions.html`, `docs/compute-unlock-plan.html`, `docs/*-story.html`, `docs/archive/`.

## Wording

- "Context-perturbation MIA" = CoDeC, ReCaLL, Con-ReCall (vs target perturbation: neighbour attacks). Not "prefix MIA", not "in-context MIA".
- **Member / non-member**, not seen / unseen. Member = red, non-member = blue; context helped = green, hurt = red.
- "Share score" (share of targets hurt by context), not "CoDeC score". "Contamination" only for the application or when quoting prior work.
- **Per-window scaling (Chronos-T5):** on Chronos-T5, skipping the first value fixes the boundary jump, and binning a target with a mismatched scale breaks token alignment (`outputs/g1b_analysis`: 64-copy reference AUC 0.724 at training scale vs 0.540 at own scale). Keep this in mind as a real Chronos-T5 / data-scale mechanism, not a hard blanket rule across all models.

## Decisions (current state)

- **Own-history designs (nuanced, updated 2026-12-21):** Originally omitted to mirror how an LLM scores a target with no prior input. Now allowed when improving attacks or evaluating forecasting-only models (`docs/c3-plan.md`, `outputs/g1b_analysis`: 0.928 with own past vs 0.540 without at 64 copies). However, for **context-perturbation MIA (CoDeC, ReCaLL, Con-ReCall)**, stay faithful to what the original authors designed so reviewers cannot fault deviations.
- **No CPU cluster** (2026-11-17): all model runs on wurm.

## Working with Ronald

- Always follow the global **`speak` skill** (`~/.gemini/config/skills/speak/SKILL.md`) for chat, notes, stickers, reports and slide text.
- He owns direction, priorities and deadlines. The agent's role is a senior researcher alongside him: keep him on track, point out the better question, the cheaper test, the stronger baseline, the cleaner design. After a result or plan, add a one-line "Branches" note with one recommendation (or "none worth taking") — never a menu. Don't plan around deadlines; don't reopen closed decisions without new evidence.
- **Minimal setup that grows naturally.** No tooling "just in case"; propose the small version first.
- **Respect user edits:** before modifying any file Ronald may have touched (notebooks, docs, `GEMINI.md`), read the current version and patch specific sections/cells; never silently re-add sections he removed.
- **Notebooks:** small cells, one step each, markdown explaining why, exploration cells (`shape`, `head`, a printed example). Write and compile-check them; do **not** execute notebooks on his behalf — Ronald runs them.
- **Fail fast before long runs:** chain setup with `set -e` / `&&`, confirm exact config settings before launching, and verify what actually ran afterwards. Don't start long runs (local or GPU) without asking; say how long they will take.
- Reports are standalone HTML in `docs/`, mostly visuals, little text (see `docs/STYLE.md`). Do not publish externally unless asked.
- **Missing counterparts:** whenever a result exists on one side and not the other (text vs time series, prior paper vs our runs, a benchmark's check vs ours), add a row to `docs/missing-counterparts.md` with what the counterpart would take. Read that file first whenever experiments or next steps are discussed, and describe the relevant gaps in plain words (not by bare row numbers).
- **Commits:** batch edits and commit only when Ronald says so (never after a talk edit on his behalf). Numbers for the thesis come only from `outputs/` (job results), never from local notebook runs.
- **Papers:** local PDFs live in `~/Downloads/Papers`.
- **Supervisor diary (Google Doc):** `https://docs.google.com/document/d/1k0OvhVq2B3CJQYaUkK8nacGIcs2MXkRDvOT19JSdCgc/edit` ("Diary: Context-perturbation MIA for time series"). Edit only when asked (read first, patch via `requiredRevisionId`, never touch Ronald's own sections). Format: reporting only, no prose, no ticket numbers; colour-only status in narrow first column (yellow = question, white = ongoing, green = done, grey = skipped); open goals as nested bullets (bold names, no highlight); "Done" and "On hold" as 2-column tables (`colour cell | one line`).

## Environment

- `uv` project, Python 3.12, versions pinned in `uv.lock`. Add packages with `uv add <pkg>` (never `pip install`); restart the kernel afterwards.
- Jupyter kernel **"codec-ts (uv)"** points to `.venv`. Run Jupyter with `uv run --with jupyter jupyter lab`.
- Hugging Face login required (MIMIR is gated): `uv run hf auth login`.

## Method conventions (these decide whether numbers match the paper)

- **Tokenize context, separator and target separately and join the ID lists.** Tokenizing one joined string changes the target's first token (`"At"` 3404 vs `" At"` 2058).
- **Skip = token 0 + the first 10 predictions**: score target tokens 11…end. In Fig. 1 the cumulative line starts at 0 on token 10 (not counted).
- **Separator:** App. C.2 says `"\n\n"`. Fig. 1 is reproduced exactly with `" "`; on Table 3's gsm8k, `"\n\n"` moves our score toward the paper (3.7% → 2.1% vs paper 0). Treat it as an explicit setting and keep results per separator in separate folders.
- **Store all target tokens** (from token 1) and apply the skip in the analysis.
- **Seeds/runs:** CoDeC averages Δ over 5 context draws, then takes the sign. Single draws give about twice the score on unseen data. Store each draw separately.
- Model in **float32**, log-softmax in float32. Output layer only on scored positions: `model.base_model(...)` + `model.get_output_embeddings()(hidden[positions])`. Batch with right padding (no mask needed: the model is causal). Verified equal to single passes (max diff ~1e-4).
- A **"compute once, score many times"** split: slow code only saves raw per-token log-probs; every score, AUC and plot is computed from the saved files.

## Provenance

- Every job wraps its work in `RunRecord` (`src/run_record.py`): it writes `run-<UTC time>.json` next to the job's outputs with the git commit (and uncommitted changes), config, package versions, `uv.lock` hash, hardware, data revisions (`record.add_data(...)`), duration and final status.
- Commit before launching a job, so the recorded commit exists. Numbers for the paper or thesis come only from `outputs/` (job results), never from local notebook runs.

## Local compute (MacBook Air M4, 16 GB, fanless)

- Usable memory ≈ 10 GB. Pythia-1.4B fp32 = 5.6 GB weights. Phi-4-mini only in bf16 (tight); phi-4/Devstral don't fit.
- Measured: Pythia-1.4B fp32 ≈ 370 tokens/s on real batches (1.66 s per gsm8k target, 6 sequences). Pythia-410M ≈ 3.4× faster.
- **Open notebook kernels keep their models in memory** (this caused 13 GB of swap once). Check with `top -l 1 -o mem -n 10 -stats pid,mem,command`; shut kernels down when done. `vm_stat -c 3 2` shows whether it is swapping *now*.

## GPU cluster (wurm)

- Read the **`wrun` skill** (`~/.gemini/config/skills/wrun/SKILL.md`) before any GPU work. Summary: GPU work only as submitted jobs; jobs get **no arguments and no forwarded environment** (settings via `export` in `run.sh` or a config file); pre-fetch data and models in the workspace (jobs may be offline); `--time` is a kill deadline (`0:30` = 30 min, `30` = 30 h); `submit` succeeding only means queued, always check final status and logs; never `wrun shell`; no reservations unless asked.
- Access: `ssh coder.rodomi` → Coder workspace, user `coder`, home `/home/coder`, 1.3 TB free. `wrun` and `uv` are in `~/.local/bin`, which non-interactive ssh does not put on `PATH`: use `ssh coder.rodomi 'bash -lc "wrun gpus"'`.
- Hardware: Ronald has **2 GPU slots (0 and 3)**, NVIDIA **RTX PRO 6000 Blackwell** (96 GB each). Our code uses one GPU, so run **two jobs in parallel** (one GPU each) rather than one job with `--gpus 2`.
- The workspace's `.venv` must use a **uv-managed Python** (`uv python install 3.12`, `uv venv --managed-python`, lives in `~/.local/share/uv/python` on the shared volume). The system Python is at different paths in the workspace (`/usr/bin`) and the job image (`/usr/local/bin`), so a `.venv` on either one gets rebuilt every time the other side runs.
- Jobs set `TORCH_DISABLE_NATIVE_JIT=1`: torch 2.14 compiles some ops (e.g. Pythia's rotary embedding) with Triton at runtime, which needs a C compiler the job image lacks ("Failed to find C compiler").
- Before a job: `ws uv run python src/prefetch.py` (datasets, extra files and models into the workspace cache); jobs set `HF_HUB_OFFLINE=1`.
- On the GPU, raise `BATCH_TOKENS` (e.g. 65536); bf16 is ~2× faster than fp32 but changes near-zero Δ slightly: report which dtype was used.
- Templates from the admins: `../gpu-burn` (smoke test, also in `/home/coder/gpu-burn` with a synced `.venv`) and `../train-demo` (config in, checkpoints out, resumable).

## Code ↔ workspace sync

The Mac is the source of truth for code; the workspace (`~/codec-ts` on `coder.rodomi`) only runs jobs. Never edit code on the workspace. Ronald's `~/.zsh_aliases` defines three functions, used from inside the repo on the Mac:

- `wpush`: code Mac → workspace. rsync mirror (`--delete`) of the repo including `.git`, excluding `.venv`, `data`, `outputs`, `__pycache__`, `.ipynb_checkpoints` (excluded folders are never deleted on the workspace). `wpush -n` = dry run.
- `wpull`: `outputs/` workspace → Mac, never deletes anything locally. `outputs/` is in git except the raw `logprobs/` folders (hundreds of MB; `.gitignore`): pull, then commit the small files (`config.json`, `targets/`, `run-*.json`) on the Mac. The log-probs live only on the workspace and the Mac.
- `ws <cmd>`: runs `<cmd>` in `~/codec-ts` on the workspace with a login shell (so `wrun`/`uv` are found), e.g. `ws wrun gpus`, `ws uv sync`, `ws wrun submit --gpus 1 --time 0:30 jobs/<name>.sh`.

After a dependency change: `wpush` then `ws uv sync` (never inside a job). In non-interactive shells (agents), call them via `zsh -ic 'wpush'`, or use the underlying `rsync`/`ssh coder.rodomi 'bash -lc "…"'`.
