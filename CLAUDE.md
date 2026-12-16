# codec-ts — notes for agents

Master's thesis project (Ronald, UZH, in the Agentic Systems Lab at ETH). **Thesis question (since 2026-12-03): why does membership inference that works on text models (CoDeC, ReCaLL) work less well on time-series foundation models? What is the modality shift?** The project started as an adaptation of CoDeC (Zawalski et al., NVIDIA, arXiv 2510.27055, `docs/CoDeC.pdf`) to time-series models; that is now the starting point, not the goal. Strategy notes live outside the repo in `~/Library/CloudStorage/GoogleDrive-ronalddomi4@gmail.com/My Drive/Thesis/01_Strategy/` (`brain_topic.md`); read them only when asked.

Where things are: `docs/presentation.html` (the talk, current state of the argument), `docs/knowledge-base.html` (every paper read), `docs/literature-review*.html`, `docs/architecture-transfer.html`, `docs/open-questions.html`, `docs/compute-unlock-plan.html`. Old plans and recaps are in `docs/archive/` (superseded; read only for history). Style rules for decks and reports: **`docs/STYLE.md`**.

## Wording

- "Context-perturbation MIA" = CoDeC, ReCaLL, Con-ReCall (vs target perturbation: neighbour attacks). Not "prefix MIA", not "in-context MIA".
- **Member / non-member**, not seen / unseen. Member = red, non-member = blue; context helped = green, hurt = red.
- "Share score" (share of targets hurt by context), not "CoDeC score". "Contamination" only for the application or when quoting prior work.
- The two TS quirks found early (the prefix changes the target's scale; the jump at the first value) are minor: skipping the first value fixes most of it. Don't push them as the main explanation.

## Decisions Ronald has closed (don't propose; say so explicitly if new evidence makes one worth reopening)

- **No own-history designs** (2026-11-13): the target never gets any of its own past. Experiments use CoDeC's set-up: target alone vs with one other piece as context. Old own-past results (PM1) stay citable, not extended.
- **No CPU cluster** (2026-11-17): all model runs on wurm.

## Working with Ronald

- He owns direction, priorities and deadlines. The agent's role is a senior researcher alongside him: keep him on track, point out the better question, the cheaper test, the stronger baseline, the cleaner design. After a result or plan, add a short "branches / alternatives" note with one recommendation (or "none worth taking"). Don't plan around deadlines; don't reopen his decisions without new evidence.
- Strong engineer, new to research practice. Explain **slowly and simply**, with concrete examples; define every term the first time; recap the experiment before the number; say what each number measures and what chance would be.
- **Minimal setup that grows naturally.** No tooling "just in case"; propose the small version first.
- Notebooks are also learning material: small cells, one step each, markdown explaining why, exploration cells (`shape`, `head`, a printed example). Write and compile-check them; Ronald runs them.
- Don't start long runs (local or GPU) without asking. Say how long something will take.
- Reports are standalone HTML in `docs/`, mostly visuals, little text (see `docs/STYLE.md`).
- **Missing counterparts:** whenever a result exists on one side and not the other (text vs time series, the CoDeC paper vs our runs, a benchmark's check vs ours), add a row to `docs/missing-counterparts.md` with what the counterpart would take. Ronald decides which to implement. **Read that file first whenever experiments or next steps are discussed**, and name the rows that apply. Commit only when Ronald says so (never after a talk edit on his behalf); he decides when a stopping point is reached. Numbers for the thesis come only from `outputs/`.

## Environment

- `uv` project, Python 3.12, versions pinned in `uv.lock`. Add packages with `uv add <pkg>` (never `pip install`); restart the kernel afterwards.
- Jupyter kernel **"codec-ts (uv)"** points to `.venv`. Run Jupyter with `uv run --with jupyter jupyter lab`.
- Hugging Face login required (MIMIR is gated): `uv run hf auth login`.

## Method conventions (these decide whether numbers match the paper)

- **Tokenize context, separator and target separately and join the ID lists.** Tokenizing one joined string changes the target's first token (`"At"` 3404 vs `" At"` 2058).
- **Skip = token 0 + the first 10 predictions**: score target tokens 11…end. In Fig. 1 the cumulative line starts at 0 on token 10 (not counted).
- **Separator:** App. C.2 says `"\n\n"`. Fig. 1 is reproduced exactly with `" "`; on Table 3's gsm8k, `"\n\n"` moves our score toward the paper (3.7% → 2.1% vs paper 0). Treat it as an explicit setting and keep results per separator in separate folders.
- **Store all target tokens** (from token 1) and apply the skip in the analysis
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

- Read the **`wrun` skill** before any GPU work. Summary: GPU work only as submitted jobs; jobs get **no arguments and no forwarded environment** (settings via `export` in `run.sh` or a config file); pre-fetch data and models in the workspace (jobs may be offline); `--time` is a kill deadline (`0:30` = 30 min, `30` = 30 h); `submit` succeeding only means queued, always check final status and logs; never `wrun shell`; no reservations unless asked.
- Access: `ssh coder.rodomi` → Coder workspace, user `coder`, home `/home/coder`, 1.3 TB free. `wrun` and `uv` are in `~/.local/bin`, which non-interactive ssh does not put on `PATH`: use `ssh coder.rodomi 'bash -lc "wrun gpus"'`. Logged in to wrun as of 2026-09-29. The Coder CLI on the Mac is older than the server (harmless warning).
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
