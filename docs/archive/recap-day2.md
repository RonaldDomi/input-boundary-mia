# Recap — Day 2 (2026-09-29)

**One-line status.** Day 2 moved the project from "notebooks on a laptop" to "jobs on GPUs": GPU access checked, the repo restructured, a provenance record built, and the first local attempts at Figure 3, Table 3 and Figure 9 cleared out (their findings are in `recap-day1.md`). Only `notebooks/fig1.ipynb` remains as finished work. The next step is the first GPU job.

---

## 1. GPU access

- Two GPU slots on the lab's **wurm** cluster, slots **0 and 3**, each an **NVIDIA RTX PRO 6000 Blackwell (96 GB)**. Enough for Pythia-1.4B in fp32 many times over, and for 24B models in bf16.
- Reached through a **Coder workspace**: `ssh coder.rodomi` (user `coder`, home `/home/coder`, 1.3 TB free). Jobs run in a container on the GPU host with the workspace volume mounted, so `.venv`, caches and files are the same inside a job.
- `wrun` (the job CLI) and `uv` live in `~/.local/bin`, which a plain `ssh … 'cmd'` does not put on `PATH`: use `ssh coder.rodomi 'bash -lc "wrun gpus"'`. Logged in to wrun on 2026-09-29.
- The rules come from the `wrun` skill (`~/.claude/skills/wrun/SKILL.md`): GPU work only as submitted jobs; jobs get no arguments and no forwarded environment; pre-fetch data in the workspace (jobs may be offline); `--time` is a hard kill deadline (`0:30` = 30 minutes, `30` = 30 hours); a successful `submit` only means "queued"; one GPU per job unless the code uses more.
- Workspace state: `rsync` 3.2.7 and `git` present; no git identity, SSH keys or `gh`; no Hugging Face login or cache yet; `~/gpu-burn` (the admins' smoke test) already has a synced `.venv`.
- Admin templates on the Mac: `../gpu-burn` (smoke test) and `../train-demo` (job pattern: config in, checkpoints out, resumable).

## 2. Repo restructure

```
codec-ts/
├── jobs/        GPU jobs, launch-ready          (kept strictly clean)
├── outputs/     results written by jobs         (kept strictly clean)
├── src/         code the jobs run               (run_record.py so far)
├── notebooks/   exploration and analysis        (fig1.ipynb, figures/)
├── data/        downloaded inputs, not in git   (pg75806.txt)
└── docs/        paper, recaps                   (CoDeC.pdf, recap-day1.md, this file)
```

The rules for `jobs/` and `outputs/` are in `README.md` ("Repo layout"). Decisions behind the structure:
- **Measurement code runs as jobs**, analysis happens in notebooks that read `outputs/`. Notebooks were a poor fit for jobs (no parameters, one failing cell leaves a half-run file, measurement and plots tangled together).
- **Paper and thesis numbers come only from `outputs/`**, never from local notebook runs.
- Removed today: `codec.ipynb`, `table3.ipynb`, `fig9.ipynb`, `benchmark.ipynb`, the local results, the digitized Fig. 10 values. None had been committed; their findings are in `recap-day1.md` and below.

## 3. Provenance: `src/run_record.py`

Every job wraps its work in `RunRecord(out_dir, config)`. It writes `run-<UTC start>.json` into the job's output folder at the start (`running`) and at the end (`completed` / `failed` + error): git commit, uncommitted changes, config, package versions, `uv.lock` hash, hardware (GPU, CUDA, driver), scheduler variables (never secrets), data files with their Hugging Face revision (`record.add_data(name, path)`), notes, duration. One file per run, because a resumed job runs again. Tested: success and failure both recorded, errors still propagate. Habit that goes with it: **commit before launching**, so the recorded commit contains the code.

## 4. Data recipes (rebuild loaders exactly like this)

The deleted notebooks' loaders, so the next implementation makes the same choices:

| Dataset | Seen by Pythia | Source | Field / processing |
|---|---|---|---|
| hackernews, wikipedia, github, arxiv | yes | MIMIR `iamgroot42/mimir` (gated), `cache_100_200_1000_512/train/<subset>_ngram_13_0.8.jsonl` (`wikipedia_(en)` for Wikipedia) | each line is one JSON string (a document start, ≤200 words); `train/` = members |
| full_pile | yes | MIMIR `cache_100_200_10000_512/train/full_pile.jsonl` | 10,000 samples |
| colonial_memories | no | Project Gutenberg #75806, `https://www.gutenberg.org/cache/epub/75806/pg75806.txt`, cached in `data/` | strip everything before the line after `*** START OF` and after `*** END OF`; unwrap single line breaks (keep paragraph breaks); consecutive 600-character chunks (App. B) |
| global_news | no | `NickyNicky/global-news-dataset`, `data/train-00000-of-00001.parquet` | column `full_content`, drop empty; 2023 articles |
| gsm8k | no | `openai/gsm8k`, `main/test-00000-of-00001.parquet` | column `question` only (App. A.3.2: score text without formatting) |
| amazon_reviews | no | `McAuley-Lab/Amazon-Reviews-2023`, `raw/review_categories/Subscription_Boxes.jsonl` | column `text`, reviews with `timestamp` (ms) ≥ 2021-01-01; the paper doesn't name the category, this is the smallest file |

- **Ukraine-updates page dropped** (changes daily). So Fig. 9 / Fig. 3 use 5 seen + 4 unseen datasets.
- Targets: drop texts too short to score; fixed random choice `np.random.default_rng(0).permutation(len(pool))[:N]`; each target cut to **512 tokens**.
- Fig. 1 texts: gsm8k **train** rows 4078 (target) / 2677 (context); MIMIR ArXiv members rows 208 (first abstract sentence) / 735 (first two).

## 5. Figure 9 design (from the deleted `fig9.ipynb`, never run at full scale)

Goal: 9a context size (1–4 examples; 128 / 512 / 2048 / 8192 characters) and 9b dataset size (10–1000), Pythia-1.4B, 5 runs.

- **Separator `"\n\n"`**, **float32**, 1000 targets per dataset, 5 runs.
- **Store all target tokens** (from token 1) and every run separately; apply the skip (10 predictions) in the analysis.
- **Runs:** compute both readings — *per run* (each run scored on its own, min–max over 5 = the paper's shading) and *averaged* (Δ averaged over runs, normal CoDeC). Single draws give about twice the unseen score, so this choice matters.
- **Nested contexts:** for target `i` and run `r`, one random order of the other samples, seeded by `(r, i)`. `k` examples = first `k` of it; `C` characters = the same order joined with the separator until ≥ `C`, cut at `C`.
- **Each context example cut to 512 tokens**, the same as a target (otherwise a long news article is a different text as context than as target).
- **2048-token limit:** cut the context from the front (keep the part next to the target), record `truncated`. In a small test, 1–13% of `examples` contexts and 78% of 8192-character contexts were cut.
- **9b from the `k = 1` data:** for each size `n` and run `r`, a random subset of `n` targets scored on run `r`. Caveat: the contexts came from the full pool, not from within the subset.
- Batching: sort sequences by length, pack up to `BATCH_TOKENS` padded tokens (8192 on the Mac, e.g. 65536 on a 96 GB GPU), right padding, output layer only on target positions.
- Saved in shards of 100 targets, one file per (dataset, mode, shard); existing shards skipped, so jobs resume.
- Cost on the Mac: ~18,000 tokens per target per mode (≈ 50 s at 370 tokens/s) → days at full scale. On the GPUs: hours at most.

## 6. Open threads carried over

- **Table 3 gap** (gsm8k 3.7 / 3.3% vs paper 0 / 1; `"\n\n"` brings test to 2.1%): next test is a full run storing all tokens, then sweep skip = 0…10. After that, bf16 via the near-zero shortcut (rerun only draws with |Δ| < 0.1, same targets and contexts; verified safe with control draws).
- Fig. 3 / Table 1 for Pythia-410M and 1.4B: the Fig. 9 `k = 1` run on 1.4B doubles as Fig. 3 data; loss and Min-K% come from the no-context pass, zlib from the text.
- Contact the authors (Besmira Nushi) once the reproduction is written up.

## 7. Lessons for agents

- Commands that chain setup and a long run must **stop at the first error**. A failed edit once launched a full-scale 1.4B run by accident.
- **Read Ronald's notebook before changing it** and patch cells; don't regenerate files he has edited.
- **Open notebook kernels keep their models in memory**; check before measuring anything (once caused 13 GB of swap).
- Background commands are easy to lose track of: keep them short, and check what actually ran.

## 8. Next steps

1. Commit the clean repo.
2. Decide the sync (rsync up for code, down for `outputs/`); prepare the workspace: `uv sync`, Hugging Face login, prefetch data and models.
3. Smoke test: `gpu-burn` as a wurm job.
4. First real job: Figure 9 as `src/measure_fig9.py` + `jobs/fig9.sh` (+ config), with `RunRecord`; developed and tested locally at tiny scale first; analysis in a fresh `notebooks/fig9.ipynb` reading `outputs/`.
