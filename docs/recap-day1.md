# Recap — Day 1 (2026-09-28)

**Purpose.** A written baseline of what was done, found, and decided on the first
working day of CoDeC-TS, so it can be mined later for paper text and the thesis
defence document. This is the raw material — the reproduction foundation, the
sensitivity findings, and the open threads — not yet prose.

**One-line status.** Day 1 was entirely the **text-CoDeC reproduction** (the
foundation and future regression test). The time-series adaptation — the actual
thesis — has **not** started yet. What exists is a working, trusted implementation
of the original method on Pythia, plus a map of which implementation details
matter.

---

## 1. Where this sits in the thesis

- **Thesis in one idea:** adapt CoDeC (a contamination detector for text LLMs) to
  **time-series models in general** → **CoDeC-TS**, and establish when it works and
  when it fails for that modality.
- **Scope, fixed today (2026-09-28):** subject is TS models *in general* (Chronos,
  TimesFM, Moirai, …), **not** OpenTSLM specifically; the **continual-learning /
  reliability-window / LMC framing is dropped**. (`brain_topic.md` was rewritten
  accordingly; `brain.md` line updated.)
- **Framing (do not overclaim):** CoDeC's reliability is contested even for text
  (Zarzecki et al., "Reliability Gap"). The contribution is **detectability in a new
  modality** — does the in-context signal exist for TS models at all, how to build
  it, and its operating envelope — not "CoDeC is reliable".
- **Timeline anchors:** ICLR 2027 workshop (submit ~Feb 1 2027) → NeurIPS 2027
  Evaluations & Datasets track (~May 2027). **Derisk gate ~end Oct 2026:** is there
  a separable signal on a real TS model with known training data? If no → negative-
  result paper.

**Why the reproduction matters for the thesis (not busywork):**
1. An implementation you can *trust* — so when CoDeC-TS misbehaves on Chronos you
   know the bug isn't in the core method.
2. **A map of which details matter** — each has a time-series counterpart you'll
   have to decide on ("what separates two series?", "how many initial steps to
   skip?"). This is the most valuable output and it's already coming.
3. The **first public CoDeC implementation** (the paper ships no code) — a citable
   artifact and visibility.
4. A concrete reason to contact the authors (Besmira Nushi is on the contact list):
   "we reproduced you, found Table 3 depends on separator/skip — which did you use?"
   is a strong give-first email and the cheapest way to close the last gap.

---

## 2. What CoDeC is (reference for the Methods section)

- **CoDeC — Contamination Detection via Context.** Zawalski, Boubdir, Bałazy,
  Besmira Nushi, Ribalta (NVIDIA), arXiv 2510.27055. **No code released** (paper +
  a dataset URL only); reimplementation is ~100 lines.
- **Mechanism:** prepend a same-dataset in-context example before a sample, measure
  the change in the model's confidence (mean next-token log-prob). Unseen data →
  context *helps* (confidence up); memorized data → context adds nothing or disrupts
  (flat/down). **Score = fraction of samples where added context reduces confidence**
  (high = contaminated). Needs gray-box logits.
- **It is a dataset/distribution-level detector, by design — not membership
  inference.** One score per dataset. Its headline 99.9% AUC comes from separating
  *distinct* seen vs unseen datasets. → CoDeC-TS must be framed at dataset level.
- **Paper defaults (from appendices):** 1 context sample; joined by two newlines;
  score only the target's tokens; skip the first 10 target tokens; Δ averaged over 5
  context seeds; 1000 samples/dataset; continuous text split into 600-char chunks;
  ~100 samples already stable. Thresholds: >80% contaminated, <60% clean, 60–80%
  ambiguous. Seen data for Pythia comes from HF `iamgroot42/mimir`.

---

## 3. What was built today

A repo at `~/Desktop/Github/codec-ts/` (separate git repo, `git init` done, one
commit "Batman"). Four notebooks, deliberately **piece-by-piece** so the code is
readable and fixable, plus data/results/figures folders.

### Design principle: "compute once, score many times"
Separate the **expensive** part (model forward passes → save raw per-token log-probs
to Parquet, keyed by dataset/sample/seed) from the **cheap** part (everything else:
CoDeC score, mean Δ, AUC, baselines — all arithmetic on the saved table). Lets the
scoring rule change a hundred times without re-running a single model. This principle
paid off repeatedly (see §5 — most sensitivity checks were free from saved files).

### Tech stack (decided: minimal, grow naturally)
- **Mac M4 first**, cloud only when it gets slow. Don't over-engineer.
- **`uv`** package manager, pinned `pyproject.toml` + `uv.lock` (`torch==2.14.0`,
  `transformers==5.17.0`, …), Python 3.12. Registered kernel "codec-ts (uv)".
- **PyTorch + HF `transformers`**, exact log-probs for small models; fp32 for
  precision.
- Data via `hf_hub_download` + pandas (transparent; `datasets.load_dataset` avoided
  because MIMIR needs a loader script the current version won't run).
- Results as Parquet in `results/` (gitignored).

### The four notebooks

| Notebook | Goal | State |
|---|---|---|
| `fig1.ipynb` | Reproduce Fig. 1/10 (per-token confidence, Pythia-1.4B, one gsm8k + one ArXiv example) | ✅ **DONE, user happy.** Later rewritten as a clean 49-cell teaching/exploration notebook. |
| `codec.ipynb` | Reproduce Fig. 3 + Table 1 (Pythia-410M: seen vs unseen scores + AUC) | ⏸️ 3/9 datasets run (all seen), no AUC yet |
| `table3.ipynb` | Reproduce Table 3, Pythia-1.4B row, first 7 columns | ⏸️ 2/7 columns run (both gsm8k), separator test done |
| `benchmark.ipynb` | Hardware/perf: verify memory + timing claims on the M4 | ✅ ran; confirmed real speed & memory behaviour |

---

## 4. Reproduction results so far

### fig1.ipynb — Figure 1/10 (DONE)
Reproduces the per-token log-prob-change figure closely, same model / texts / tokens
(gray "no-context" bars match the paper to ±0.02).

| | Ours | Paper |
|---|---|---|
| gsm8k final cumulative Δ | **+15.01** | ≈ +14 |
| ArXiv final cumulative Δ | **−13.96** | ≈ −14.11 |

- All four source sentences found in the real data and verified character-identical.
  gsm8k target = train row 4078, context = train row 2677. ArXiv target/context =
  MIMIR ArXiv *member* rows 208/735 (target = first abstract sentence, context =
  first two — undocumented; found by comparison).
- **Key finding — the separator.** App. C.2 says "two newlines", but the figure is
  reproduced almost exactly by a **single space**. With `\n\n` we got +16.2/−12.4;
  with `" "` the ArXiv panel matches token-for-token. The paper likely made the
  figure with separate code.
- Blue cumulative line starts at 0 on the last skipped token ("boys" is the first
  counted token — token 11); this cosmetic detail was chased down and matched.
- `figures/paper_fig10_digitized.json` holds the paper's per-token values read off
  the PDF pixels, for overlay comparison.

### codec.ipynb — Figure 3 / Table 1 (3/9 datasets)
Pythia-410M. Run stopped after 3 seen datasets; **all three match the paper.**

| Dataset | CoDeC score (5 seeds) | Paper (Fig. 11) |
|---|---|---|
| wikipedia (seen) | **100%** | ≈ 99% |
| hackernews (seen) | **99%** | ≈ 99–100% |
| github (seen) | **97%** | ≈ 97–100% |

- **No AUC yet** — needs the unseen datasets (Colonial Memories, Global News, gsm8k,
  Amazon). AUC (target 100% for Pythia-410M) is *the* key number.
- These 3 files predate the skip fix (one extra token/sample; tiny effect but would
  mix conventions on a rerun). Decision pending: delete+recompute, or trim.
- Slow (5–8 min/dataset): still one pass at a time; `table3.ipynb` has the batched
  version to port over.

### table3.ipynb — Table 3, Pythia-1.4B row (2/7 columns)
Each cell = the CoDeC score of that benchmark for Pythia-1.4B (Pythia is the paper's
**clean reference model** — trained on the Pile (2020), so almost every benchmark is
post-cutoff and should score low).

| Column | Ours (space sep) | 95% range | Paper |
|---|---|---|---|
| gsm8k (test) | **3.7%** | 2.6–4.9 | 0 |
| gsm8k (train) | **3.3%** | 2.2–4.4 | 1 |

- **Qualitatively reproduced** (near 0, clean, train ≈ test), but **~3 points high**
  and the paper's values fall *outside* our ranges — so it's a real setup
  difference, not sampling luck.
- Batched measurement verified equal to single passes (max diff 0.00015).

### benchmark.ipynb — hardware reality check
- **~1.66 s per gsm8k target** (6 batched passes, ~610 real tokens) on the M4 → the
  machine reaches ~**1 TFLOPS** in practice, not the 2 assumed. Earlier "~1 s"
  estimate was optimistic; `table3`'s 1.5–1.7 s/target is the true speed, not a swap
  artefact.
- Memory: Pythia-1.4B fp32 = 5.28 GB weights; PyTorch caches push the process to
  ~7.9 GB peak / ~10 GB reserved. On 16 GB it fits but not comfortably →
  16-bit for anything bigger. `torch.mps.empty_cache()` / shutting kernels frees it.
- Model-size / feasibility ladder (fp32 unless noted): Pythia-410M/1.4B local;
  Phi-4-mini (3.8B) only in bf16, tight; phi-4 (14.7B) and Devstral (23.6B) → cloud.
  **No quantization for reproduction** — it changes every log-prob, which is exactly
  what CoDeC measures.

---

## 5. The sensitivity map (the most reusable finding)

Getting *close* to the paper taught more than the exact numbers. Which knobs move a
low score, ranked:

| Knob | Effect on low (unseen/clean) scores | Notes |
|---|---|---|
| **Skip length** (tokens ignored at target start) | **Biggest lever.** Every +5 skipped tokens raises the score ~1.5–2 pts. Context helps *most* at the target's start, and skipping throws that away. | So skipping *fewer* pushes toward the paper's 0. Can't test from saved files — tokens 1–10 weren't stored. |
| **Separator** (`" "` vs `"\n\n"`) | `\n\n` moved gsm8k-test 3.7% → **2.1%** (closes ~half the gap). | Fig. 1 wanted `" "`, Table 3 seems to want `"\n\n"`. Contradiction inside the paper. |
| **# seeds** (context samples averaged) | 1→5 seeds *halves* unseen scores (~8% → ~3.7%); pushes *seen* up toward 100%. So more seeds = better separation, but the score depends on N_seeds (paper doesn't state Table 3's count). | Curve flattens — more seeds help a little, won't reach 0. |
| **Precision** (fp32/bf16/fp16), CPU vs MPS | Barely matters — only draws with Δ ≈ 0 can flip sign. | fp32-CPU == fp32-MPS exactly. |
| **Aggregation** (prob vs log-prob, majority vote, median) | No consistent improvement; median is far off. | — |

**General lesson:** *low* scores are fragile (a thin tail of draws with Δ just below
0 — only ~3.9% of gsm8k draws within ±0.02 of zero), so small details swing them;
*high/seen* scores (≈100%) are robust. Every one of these knobs has a TS analogue.

**Bugs guarded against:** tokenize context/separator/target **separately and join
token IDs** (tokenizing the joined string changes the target's first token → unfair
Δ). The TS counterpart is per-window rescaling: the target must be normalized the
same way in both passes.

---

## 6. Reproduction targets (the scoreboard)

The reproduction "passes" when, for Pythia:
1. AUC (seen vs unseen) = **100%** (Pythia-410M, Table 1).
2. All seen Pile subsets score **≈ 95–100%**.
3. gsm8k lands **≈ 0–5%**.
4. Colonial Memories / Global News / Amazon land in the **≈ 25–60%** band.
5. (Table 3) Pythia-1.4B row matches within the stop-rule tolerance.

Baselines to beat/report (Table 1, Pythia-410M): CoDeC 100.0% vs loss 75.0%,
Min-K% 76.2%, zlib 92.3%. Loss & Min-K% are **free** from the stored no-context pass;
zlib needs only the text (no model).

**Stop-rule (set this explicitly):** e.g. *within the statistical range, or within
~3 points, with the same conclusions, within one more working day.* Beyond that,
document the bounded discrepancy — a legitimate reproduction result (the "Reliability
Gap" paper publishes exactly this). Distinguish: engineering changes (batching, etc. —
do freely, verified no effect) and better-measurement changes (store more — do
freely) from **method changes** (skip, separator, seeds — these are *findings*,
reported as variants, never silent fixes).

---

## 7. Open questions / discrepancies

1. **The Table 3 ~3-point gap.** Separator explains ~half. **Skip is the prime
   remaining suspect** but can't be tested from saved files. → Change `table3.ipynb`
   to store *all* target tokens and apply `SKIP` in analysis; rerun gsm8k test+train
   with `\n\n` (~25 min each, full run — skip moves Δ too much for the near-zero
   shortcut); then sweep skip = 0…10 against paper's 0/1.
2. **Which separator did the paper actually use** for Table 3 vs Fig. 1? (Likely
   `\n\n` for Table 3, `" "` for the figure.)
3. **AIME "2%" puzzle** — only 30 problems can't give 2% by a plain fraction. Guess:
   1000 draws with replacement, each a different random context (`SMALL_DATASETS =
   "resample"`). Untested.
4. **Undocumented choices** the paper leaves open: Amazon category (we used
   Subscription_Boxes, smallest), how much of long news articles is used, which text
   field per Table-3 benchmark, target truncation (512 tokens).

---

## 8. Next steps (priority order)

**A. Finish the text reproduction (foundation).**
1. Table 3: implement store-all-tokens + skip-in-analysis, rerun gsm8k with `\n\n`,
   resolve skip; then stop by the stop-rule and **write up the sensitivity findings**.
2. **Fig. 3 + Table 1 for Pythia-410M** incl. baselines (loss, Min-K%, zlib) — the
   headline reproduction; `codec.ipynb` is 3/9 done and mostly built. Port batching
   from `table3`; run the unseen datasets → the AUC.
3. **Fig. 9 ablations** — dataset size is *free* (subsample saved results); context
   size is cheap reruns. Tells you the sample/context budget for the TS work.
4. **Fig. 6 fine-tuning** on a small Pythia — the **controlled-contamination
   template**, needed directly for TS models where training data is unknown.
5. (Optional) **Fig. 4 on Pythia checkpoints** — Pythia publishes 154 training
   checkpoints, a cheap local variant of the OLMo training-dynamics figure.
6. **Then email the authors** (Nushi) with the reproduction + settings questions.

**B. Start the actual thesis (TS adaptation) — the derisk.**
- **The one experiment that decides everything: Chronos-T5-small, Benchmark I
  (in-domain/seen) vs Benchmark II (zero-shot/unseen).** Chronos has native
  log-probs (binned tokens) → smallest step from CoDeC, and its paper hands you a
  seen/unseen split. Try in-context-example options a–c; report which carries signal.
- Derisk gate ~end Oct: dataset-level AUC on Chronos + one controlled fine-tune
  (inject a Benchmark II dataset, check the score rises). Go / negative-result.

---

## 9. Directly reusable for the paper / thesis

Material generated today that maps onto paper sections:

- **Motivation.** (i) Audit the "zero-shot" claim of TS foundation models (ETT,
  Electricity, Traffic, Weather, M4, Monash sit in public pretraining corpora;
  disclosure is self-reported). (ii) Privacy angle: "was my data used to train this
  model?". (iii) Copyright/memorization angle: contamination detection is exactly the
  evidence the training-data lawsuits (Bartz v. Anthropic, NYT v. OpenAI, Kadrey v.
  Meta) turn on — one sentence in the intro.
- **Method — the three design decisions for TS** (the heart of the port):
  1. *Confidence* = the model's own **proper scoring rule** by output type: log-prob
     (Chronos, categorical bins), NLL (Moirai/Lag-Llama/Toto, distributions), CRPS /
     pinball (TimesFM/Chronos-Bolt/TiRex, quantiles), MSE only as last resort.
  2. *In-context example*: (a) longer history [confounded], (b) another series from
     the same dataset [needs a difference-of-differences calibration control],
     (c) extra channel [most natural], (d) built-in support examples [few models].
     Reporting which carry signal is itself a contribution.
  3. *Scoring*: report sign fraction **and** mean Δ **and** a paired test (the PoC's
     GPT-2/ETTh1 0.000 shows the sign alone collapses on numeric data).
- **TS-specific pitfalls (don't exist for text):** per-window **rescaling** (joining
  context changes target scaling — fakes signal), **shared structure** (seasonality/
  trend spread contamination across unrelated datasets — controls must be genuinely
  distant), **synthetic data** (Chronos trains on KernelSynth — synthetic controls
  need a different generator). *In our favour:* TS models are small (8M–700M) and
  trained many epochs → likely *more* memorization, stronger signal.
- **Ground truth is available (biggest advantage over the old plan):** Chronos
  Benchmark I vs II; Moirai's LOTSA is public; GIFT-Eval's held-out pretraining
  split (verify); **size ladders on the same data** (Chronos tiny→large,
  Moirai s/b/l) answer the Reliability Gap's model-size critique directly; unseen
  controls = post-cutoff datasets + data you record yourself.
- **Evaluation plan — "good graphs / bad graphs":** favorable regime (seen vs
  distinct-unseen, dataset-level AUC) + hard regime (small datasets, same-
  distribution splits, distribution shift, model size). Together = the operating
  envelope = a strong ED paper.
- **Related work:** "Reliability Gap" (Zarzecki et al., 2606.03305) is the nearest
  paper — **not a scoop** (text-only, zero TS mentions); borrow its failure-mode
  taxonomy and its models×splits×methods table format. Plus the CoDeC parent and the
  contamination-detection family (MIA, Min-K%/++, zlib, dataset inference).
- **Reference primer** (from today's explanations — useful for background/appendix):
  the Pile (825 GB, 22 subsets, EleutherAI 2020; taken offline 2023 over Books3;
  Pythia = same data, known order, 154 checkpoints); MIMIR (1000×≤200-word Pile
  excerpts, members vs non-members, gated); Parquet vs JSONL; tokenizer/log-prob
  mechanics; the two-stage forward pass (body always runs; output layer only on
  scored positions).

---

## 10. On the weekly writing habit

The "1 day a week of writing" is best spent turning these raw pieces into artifacts,
not producing new results. Concrete first targets, in order of readiness:
1. **A reproduction report / methods draft** — §2, §3, §5, §6 are basically ready;
   the sensitivity map (§5) is a genuine finding worth a subsection.
2. **The intro/motivation** (§9) — stable, doesn't depend on results.
3. **Fig. 1 is publication-ready** — a clean per-token illustration of the mechanism.
4. Leave the results/audit sections until after the derisk (§8B).

Keep this file updated as the numbers move; it's the running bridge between the code
and the written thesis.
