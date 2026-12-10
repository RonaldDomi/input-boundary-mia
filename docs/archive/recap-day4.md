# Recap — Day 4 (2026-10-08 to 2026-10-26)

**One-line status.** CoDeC has been ported to Chronos-T5, with all six experiments (E1–E6) done. On this model the detection transfers and is causal: training on a dataset raises its score. But CoDeC's explanation (in-context learning) does not hold. The working ingredient is "a prefix disturbs familiar data more", which is the ReCaLL effect. The results were presented to the group as a talk on 2026-10-26.

---

## 1. Where everything is (for the thesis writing)

| what | where |
|---|---|
| **Main results, short** (the 7 findings, caveats, follow-ups) | `docs/t5-findings.html` |
| **All results, long** (every table and plot of E1–E6, the questions asked along the way) | `docs/t5-all-results.html` |
| Default settings, fixed **before** any number was seen (the pre-registration) | `docs/codec-t5-defaults.md` |
| What could go wrong when moving to time series (brainstorm, 2026-10-08) | `docs/first-issues.md` |
| Framing; how a target and its windows are chosen | `docs/framing.html`, `docs/point1-target.html`, `docs/point1c-windows.html` |
| Literature: Chronos-T5 fragility, ReCaLL, perturbation methods, TSFMAudit | `docs/literature-t5-fragility.html` |
| Time-series models overview | `docs/ts-models.pdf` |
| Talk "How to tell if a model has seen the data before" (one self-contained HTML file, press P to present) | `docs/contamination-detection-talk.html` |
| Text reproduction (Pythia, Fig. 1/3/8a/9) | `docs/recap-day1.md` … `recap-day3.md`, `notebooks/fig*.ipynb` |

Notebooks, in the order they were written:

| notebook | what it is |
|---|---|
| `ts_intro.ipynb` | first contact with Chronos-T5: tokens, scaling, the log-prob of a future |
| `chronos_explore.ipynb` | small vs large; a first look at seen / unseen data |
| `datasets.ipynb` | the dataset catalogue: which datasets are seen, unseen or cousins |
| `codec_t5_first.ipynb` | the first CoDeC test with the fixed defaults (Mac) |
| `context_effects.ipynb` | what raises and what lowers confidence (almost everything lowers it) |
| `codec_t5_steps.ipynb` | six settings varied one at a time (Mac) |
| `fragility_confounds.ipynb` | **E1**: is it just dataset properties? |
| `t5_results.ipynb` | **E2, E3, E4, E6** analysis (reads `outputs/` only) |
| `e5_mechanism.ipynb` | **E5** analysis: attention, sharpness, copying |

Code: `src/codec_ts.py` (the method), `src/ts_data.py` (datasets, targets), `src/measure_ts.py` (scoring job), `src/finetune_ts.py` (E4), `src/mechanism_ts.py` (E5). Jobs in `jobs/e*.json|sh`; results in `outputs/ts_e*/` (small files in git; raw log-probs and E4 checkpoints only on the Mac and the workspace).

## 2. What was found (details in `t5-findings.html`)

1. **The separation is real and grows with size (E2).** AUC at large: CoDeC 0.89, loss 0.54, Min-K%++ 0.65.
2. **It is not in-context learning (E2, E4).** Noise or another dataset in front separates almost as well. Same-dataset context adds nothing over them (relative AUC ≈ 0.5).
3. **It is specific to a prefix (E6).** Wiggling the target's own history separates nothing (AUC 0.46–0.55). But that wiggle was much harsher than any prefix.
4. **Exposure causes it (E4).** Fine-tuning on a random half of 14 unseen datasets raises their score (+0.20, p = 0.001), already after 250 steps.
5. **It detects the source, not the values (E3).** Inside one series, the trained part and the held-out end look the same.
6. **It is not dataset properties (E1).** Regularity, sparsity, scale and length don't differ between seen and unseen, and don't explain the signal.
7. **Mechanism (E5).** Attention is the same for seen and unseen data. Training makes predictions sharper, and a sharper prediction loses more from the same shift a prefix causes. Copying from the context contributes too.

## 3. Open problems raised in the talk (for group feedback)

- **The context is tiny:** 384 values, about 2 windows. On text, the context is a whole example of hundreds of tokens.
- **No separator between examples:** pieces are glued together directly, so the model sees one long, jumpy series.
- **Few datasets:** what limits us is how long the series are, not how many there are. A target needs 128 past values plus at least 16 future values, which leaves 31 datasets (17 seen, 14 unseen). One dataset moves an AUC by about 0.07.

## 4. Next steps

Follow-ups for Chronos-T5 (from `t5-findings.html`):

1. **A gentler target perturbation** (noise smaller than one bin, or only a few values changed) to settle finding 3.
2. **A weaker, more realistic exposure in E4** (TSMixup-style mixing, more random group splits, another learning rate), closer to the dose a real pretraining run gives.
3. **A causal test of the mechanism:** remove the copy pathway (mask or ablate the copying heads) and check whether the seen/unseen gap shrinks.

Beyond Chronos-T5:

4. **A second model with a different design**, to turn "works on Chronos-T5" into "when does this work". Chronos-2 is the natural candidate, because it is built to read related series, so same-dataset context *should* help there. Chronos-2 vs Chronos-2-Synth (same model, synthetic-only data) gives a ready-made seen/unseen pair (`first-issues.md`).
5. **Decide the thesis framing** with the supervisor: is it "CoDeC transfers, but as a prefix-disturbance detector" (a ReCaLL-for-time-series result), or does the project need a model where the in-context-learning story actually holds?
6. **Feed in the group's feedback** on the three open problems above.
