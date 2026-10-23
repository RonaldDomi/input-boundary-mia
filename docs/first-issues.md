# First issues: a brainstorm (2026-10-08)

Loose notes from a first look at what could go wrong when moving CoDeC from text to time-series models. They came out of two agent reviews (a red-team read of the plan, a literature scan) and a discussion afterwards. Nothing here is decided; the "ideas" are possibilities, some of them probably wrong, and none is a plan.

## Context worth remembering

- **TSFMAudit** (Li et al., Salesforce, May 2026, arXiv 2605.26161) already audits time-series foundation models for pretraining contamination: six models, 187 datasets, using fine-tuning dynamics (contaminated datasets are learned faster). Results are weak (MCC ~0.13). Nothing context-based seems to exist yet. A possible angle: training-free, context-based, compared with TSFMAudit.
- Related background: Meyer et al. (arXiv 2510.13654, dataset lineage across 22 models), Kong et al. (arXiv 2609.21425), GIFT-Eval's leakage appendix. Not checked in detail.
- Chronos-T5 is the only well-known model that combines fully listed training data, exact probabilities and an official seen/unseen split (Benchmark I / II). Chronos-2 and Chronos-2-Synth (same model, synthetic-only data) form a natural pair.

## The issues, with some thoughts on each

**1. What does "seen" mean for a time series?**
Chronos trained on earlier periods of the Benchmark I series and was tested on their last part. "Seen source, unseen time range" is common, and CoDeC works at dataset level, so it may not tell the two apart.
- Thoughts: maybe source level is the natural question for CoDeC, and the time-range leak a secondary experiment or a limitation. Or maybe the time-range leak is the more interesting question. Unclear.

**2. Seen and unseen datasets differ in obvious ways.**
Benchmark I is mostly long, high-frequency data; Benchmark II has many short yearly and quarterly series. Any feature that tracks frequency or length could "separate" them.
- Thoughts: a check with simple features only (frequency, length, seasonality) before running any model; comparing datasets with matching frequency (hourly vs hourly, daily vs daily). How many such pairs exist is unknown.

**3. Does a forecaster learn anything from another series in front?**
Gluing another series before the target looks like a sudden jump. The model may ignore it, or be confused by it on every dataset. TimesFM reportedly needed extra training before related series helped; Chronos-2 is built to read neighbouring series.
- Thoughts: compare several kinds of context (same dataset, unrelated dataset, shuffled, the target's own earlier history). If same-dataset context helps no more than unrelated context, the transfer may simply not work, which would itself be a result.

**4. Scaling.**
Chronos divides the whole input by its average size before turning values into bins. A context series with a different size changes how the target is represented, much like the tokenization issue on text.
- Thoughts: scale each piece separately so the target looks identical with and without context; a check that an empty context gives Δ = 0. A gap of missing values as a separator might be worth trying. Needs a look at how Chronos's tokenizer can be called directly.

**5. Exposure may be too weak to detect.**
Chronos saw its real training data mostly blended with other series (TSMixup) plus synthetic data. A null result would be hard to interpret.
- Thoughts: making contamination ourselves (fine-tuning on a random half of some unseen datasets, at a few training lengths); Chronos-2 vs Chronos-2-Synth as a natural comparison. Which answer key would be primary is open.

**6. Simple baselines may look strong.**
Chronos is better on its training datasets by design, so plain error may already separate seen from unseen.
- Thoughts: error relative to a simple forecast ("same as one cycle ago"), Min-K% over time steps, the simple features from issue 2, and TSFMAudit if its code runs.

**7. Counting the sign of Δ may not mean much.**
If gluing anything in front lowers confidence a bit every time, almost all Δ are negative everywhere.
- Thoughts: also look at mean Δ, and at "same-dataset context minus unrelated context". Which one would be the main number is unclear.

**8. How much of its own history the target keeps.**
The counterpart of the text skip. Too little history, and any context helps; too much, and context is ignored.
- Thoughts: a few lengths measured in seasonal cycles. Short yearly and quarterly series may not fit at all.

**9. Many choices, few datasets.**
Trying many variants on ~40 datasets risks finding something by luck.
- Thoughts: separate practice and test datasets (by source), and writing down what would count as success before looking. What thresholds would be sensible is open.

**10. "Unseen" datasets that are cousins of seen ones.**
M4 Quarterly/Yearly (unseen) vs other M4 parts (seen); Australian Electricity vs Electricity; datasets with the same name meaning different data ("Weather").
- Thoughts: treat them as a separate "related" group.

## Smaller points that came up

- Models differ in what "confidence" can mean: exact probabilities (Chronos-T5), probability curves (Moirai, Lag-Llama, Toto), or only ranges / quantiles (TimesFM, Chronos-Bolt, Chronos-2). Results across models may not be directly comparable.
- Lag-Llama reads only 32 time steps, too few to put much in front.
- Precision: on text, bf16 flipped ~3% of Δ signs.
- Wording of any audit result matters: training on a train split is legitimate, and the false-positive rate on models with known data would need to be known first.
- Scope ideas that seem to belong later, if at all: multivariate context, time-series language models (Qwen- or Llama-based), medical signals (ECG/EEG; strong privacy motivation, slow data access).

## Open questions (no answers yet)

- Source level or time-range level: which question is the interesting one?
- Which answer key: Chronos's lists, our own fine-tuning, or the Chronos-2 / Synth pair?
- What result would count as "it works"?
- Is "training-free, context-based, compared with TSFMAudit" a strong enough contribution?
- Do simple features already separate Benchmark I from II?
- Where to get the Chronos datasets (possibly `autogluon/chronos_datasets` on Hugging Face, unchecked).
- Does TSFMAudit's code run on Chronos?
