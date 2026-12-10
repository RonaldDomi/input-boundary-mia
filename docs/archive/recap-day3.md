# Recap — Day 3 (2026-09-29 afternoon to 2026-09-30; written 2026-10-08)

**One-line status.** The text reproduction is essentially done. The method lives in `src/`, runs as GPU jobs, and reproduces the paper's main claims for Pythia: Fig. 1 exactly, Fig. 8a within ~0.02, every claim of Fig. 9, and CoDeC's column of Table 1 (AUC 100% for Pythia-410M and 1.4B). The baselines' numbers differ from the paper's for reasons we can explain (our dataset mix). The time-series work (CoDeC-TS) has not started; the derisk gate is end of October.

---

## 1. Code: from notebooks to `src/`

| file | what it does |
|---|---|
| `src/data.py` | `DATASETS` (name → seen by Pythia), `download(name)` (local path, HF cache), `load(name)` (all usable texts of a dataset), `gutenberg_chunks` (600-character chunks). 9 datasets: hackernews, wikipedia, github, arxiv, full_pile (seen, MIMIR); colonial_memories, global_news, gsm8k, amazon_reviews (unseen). The Ukraine page is dropped. |
| `src/codec.py` | `load_model`, `tokenize`, `select_targets` (fixed random choice, cut to 512 tokens, ≥12 tokens), `context_order` (random order of the other targets, seeded by (run, target): nested contexts), `example_context`, `char_context`, `fit_window` (cut context from the front to 2048 tokens), `build_pairs`, `target_logprobs` (batched model pass, output layer only on target positions), `delta`, `codec_score`. |
| `src/measure_fig9.py` | The job script: config in, per-token log-probs out (Parquet shards of 100 targets), inside a `RunRecord`. Resumable (existing shards skipped); refuses to resume with changed settings. Used for both Fig. 9 and Fig. 3. |
| `src/prefetch.py` | Downloads datasets, the gsm8k train split (Fig. 1 texts) and Pythia-70M/410M/1.4B into the workspace cache. Run on the workspace, never in a job. |
| `src/smoke.py` | GPU smoke test: GPU visible, data and model load offline, Fig. 1 value reproduced, throughput in float32 / TF32 / bf16. |

Checks: batched = single passes (max diff ~1e-6 on the Mac); `src/codec.py` reproduces Fig. 1 exactly (+15.01); sharded scoring = scoring in one go (max diff 3e-4, from batch shapes on MPS).

Notebooks added: `fig9_poc.ipynb` (whole pipeline on Pythia-70M, 20 targets), `src_walkthrough.ipynb` (every function of `src/`, mostly on mock data; learning material), `fig8a.ipynb` (local run, Pythia-1.4B, 100 targets), `fig9.ipynb` and `fig3.ipynb` (analysis of the jobs; read only `outputs/`).

## 2. GPU setup: three traps, all fixed

| symptom | cause | fix |
|---|---|---|
| `LocalEntryNotFoundError` for gsm8k train (job 49) | the smoke test needs the Fig. 1 texts (gsm8k **train**), prefetch only had **test** | `EXTRA_FILES` in `prefetch.py` |
| the job rebuilt `.venv` on start | system Python is `/usr/bin/python3.12` in the workspace but `/usr/local/bin/python3.12` in the job image | `.venv` on a **uv-managed Python** (`uv python install 3.12`, `uv venv --managed-python`), which lives on the shared volume |
| `Failed to find C compiler` (job 51) | torch 2.14 compiles some ops (Pythia's rotary embedding) with Triton at runtime; the job image has no compiler | `export TORCH_DISABLE_NATIVE_JIT=1` in every job script |

Also learned: `ws` only runs a command on the workspace; code changes need `wpush` first (twice the workspace ran old code). All three are in `CLAUDE.md`.

## 3. The jobs

| job | what | result |
|---|---|---|
| 56 `smoke.sh` | GPU smoke test, Pythia-1.4B | completed, 48 s. Fig. 1 = +15.01 on the GPU. Throughput: float32 19,500 tokens/s, TF32 45,500, bf16 86,700. Sign flips vs float32 on 576 Δ: TF32 4 (0.7%), bf16 19 (3.3%) → **float32 for everything** |
| 57 `fig9.sh` | Pythia-1.4B, 9 datasets × 1000 targets (Colonial Memories 693), 5 runs, 8 context sizes (1–4 examples; 128/512/2048/8192 characters), float32 | completed, 4.09 h, 312M tokens at 21,500 tokens/s, 87 shards, 404 MB, commit `4b98878` (clean) |
| 58 `fig3.sh` | Pythia-410M, same targets and contexts, 1-example context only | completed, 6.7 min, 25M tokens at 64,000 tokens/s, 79 MB, commit `0f77856` (clean) |

Same seeds and one shared Pythia tokenizer → both jobs used identical targets and contexts (checked in `fig3.ipynb`). Peak GPU memory 36 GB (1.4B) / 17 GB (410M) of 95.

**Outputs in git:** only the small files (`config.json`, `targets/` = pool row numbers, `run-*.json`); `outputs/**/logprobs/` is in `.gitignore`. The ~480 MB of log-probs exist only on the Mac and the workspace (rerunning both jobs: ~4 h of GPU).

## 4. Results

### Fig. 9a — context size (Pythia-1.4B, Δ averaged over 5 runs)

| | 1 ex. | 2 | 3 | 4 | 128 ch. | 512 | 2048 | 8192 |
|---|---|---|---|---|---|---|---|---|
| arxiv | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| full_pile | 99 | 99 | 99 | 99 | 97 | 99 | 99 | 98 |
| github | 98 | 97 | 97 | 98 | 91 | 95 | 97 | 98 |
| hackernews | 100 | 100 | 100 | 99 | 84 | 100 | 100 | 99 |
| wikipedia | 100 | 99 | 99 | 98 | 98 | 100 | 98 | 97 |
| global_news | 40 | 22 | 19 | 19 | 54 | 50 | 38 | 21 |
| amazon_reviews | 36 | 28 | 24 | 21 | 38 | 28 | 16 | 12 |
| colonial_memories | 17 | 13 | 10 | 9 | 33 | 19 | 7 | 5 |
| gsm8k | 2 | 1 | 0 | 0 | 14 | 1 | 0 | 0 |
| **AUC** | **100** | **100** | **100** | **100** | **100** | **100** | **100** | **100** |

- Seen datasets stay at 97–100%; unseen ones fall as the context grows; the gap (lowest seen − highest unseen) grows from 58 points (1 example) to 77 (4 examples). The paper's "larger contexts yield clearer separation" holds.
- 128 characters is the weakest setting (a fragment as context; HackerNews dips to 84%), as in the paper.
- The paper's unseen lines at 1 example (~53/51/43/5/2) are higher than ours (40/36/17/2), but only gsm8k is the same data; it lands on the paper's bottom lines.

### Fig. 9b — dataset size (1-example rows, subsampled)

- Even at 10 targets, seen (min 80) and unseen (max 60) per-run scores don't overlap in our datasets: "~100 examples give stable estimates" holds comfortably.
- "Variance below 1% at 1000 examples": our max − min over 5 runs is 0.3–4.7 points; below 1 only for arxiv, hackernews, gsm8k. Depends on what the paper meant by variance.

### Fig. 8a — mean Δ with 0–4 examples (1000 targets, from job 57)

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| gsm8k, ours / paper | +0.21 / +0.23 | +0.27 / +0.30 | +0.30 / +0.32 | +0.32 / +0.34 |
| full_pile, ours / paper | −0.080 / −0.075 | −0.075 / −0.070 | −0.072 / −0.068 | −0.070 / −0.066 |

Same shape; gsm8k ~0.02 below the paper throughout.

### Fig. 3 / Table 1 — CoDeC vs baselines (AUC %, 5 seen × 4 unseen = 20 pairs)

| | CoDeC | loss | Min-K% | zlib |
|---|---|---|---|---|
| ours, Pythia-410M | **100** | 95 | 90 | 80 |
| ours, Pythia-1.4B | **100** | 95 | 90 | 80 |
| paper, Pythia-410M | 100 | 75.0 | 76.2 | 92.3 |
| paper, Pythia-1.4B | 100 | 77.3 | 79.2 | 91.5 |

- CoDeC's column reproduces exactly; every baseline is below CoDeC.
- The two models agree: seen datasets within ~1 point, unseen within 0–5 (Global News 10).
- The baselines' errors are all "easy" unseen text: loss misranks Global News vs HackerNews; Min-K% also gsm8k vs HackerNews; zlib Global News vs four seen datasets.
- Why our baselines differ from the paper: (1) ~15 seen + ~20 unseen datasets per model in the paper vs 5 + 4 here, so one pair = 5 AUC points; (2) the paper's unseen set has many templated benchmarks (IFEval, HumanEval, BBQ, …), which loss-based methods score as "seen"; our unseen texts are mostly hard natural text, so loss separates them by luck; (3) zlib's formula is unspecified: the paper's axis is ~10× ours (we use mean log-prob ÷ compressed bytes).

## 5. Findings (beyond "it reproduces")

1. **A baseline's AUC depends on the dataset mix; CoDeC's does not.** The baselines look much better on our 9 datasets than in the paper. For CoDeC-TS: the unseen set must include "easy", regular series (strong seasonality), or the baselines will look better than they are.
2. **Averaged vs per-run scoring** shifts scores by up to 13 points (HackerNews at 128 characters: 84 → 71); the paper doesn't say which its lines show, and neither reading is clearly closer to its plot.
3. **The skip matters for short texts.** Amazon Reviews: 9% (skip 0) → 36% (skip 10); many reviews are barely longer than the skip. gsm8k barely moves (1.2% → 1.8%). TS counterpart: how many initial steps to ignore.
4. **The gsm8k gap is not the skip.** gsm8k test with `"\n\n"`, 5 runs, 1000 targets: 1.8% vs the paper's 0 (Table 3). Separator and skip are ruled out; still open.
5. **Precision:** bf16 flips 3.3% of Δ signs vs float32, the size of the unseen scores we try to reproduce; TF32 0.7%. Use float32 unless a variant is reported explicitly.

## 6. Open threads

- gsm8k ~2% vs the paper's 0% (Table 3).
- Zlib's exact definition in the paper.
- Optional: Table 1's baseline numbers with the paper's wider dataset set (MIMIR's other Pile parts; MATH-500, AIME 2024, IFEval, HumanEval are already in the Mac's HF cache). Each dataset ~1 GPU-minute per model. Tests the baselines, not CoDeC.
- Contact the authors (Besmira Nushi): the reproduction plus the averaged-vs-per-run and zlib questions.
- The log-probs have no backup outside the Mac and the workspace.

## 7. Lessons for agents

- **`ws` doesn't copy code**: `wpush` first, every time.
- **Smoke tests earn their keep**: three failures, each found in under a minute of GPU, none in the 4-hour job.
- **Read the user's notebook outputs, not my test copy**, when asked for conclusions; and test copies of notebooks in the scratchpad so the user's copy stays unexecuted.
- **Check silent NaNs**: a NaN Δ counts as "not below 0" (skip 20 on short targets).
- **`torch.no_grad()` changes numbers on MPS** (~1e-3): compare by-hand computations under the same mode as the code.

## 8. Next steps

1. Commit (figure 3 results, small outputs, `.gitignore`, this recap).
2. **Start CoDeC-TS** (the derisk, ~3 weeks to the gate): Chronos-T5-small on the Mac, seen (Chronos Benchmark I) vs unseen (Benchmark II) datasets; in-context example = another series of the same dataset; both passes must scale the target the same way; baselines (loss, lowest-k%, compression) from the start, with some very regular series among the unseen.
3. If there is a signal: more models (Moirai, TimesFM) and sizes (Chronos tiny → large); a controlled contamination test (fine-tune on an unseen dataset, the score should rise; the TS version of Fig. 6).
