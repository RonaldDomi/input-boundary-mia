# CoDeC on quantile models (Chronos-2, TimesFM-2.5): plan and default settings

Fixed on 2026-10-28, before any number on these models was computed on real scale (only 4-target smoke tests on
the Mac, used to check the code). As for Chronos-T5 (`codec-t5-defaults.md`), the main results use these values;
every variation listed here is run and reported; nothing is chosen afterwards by looking at the seen/unseen
separation. A change after seeing results is reported as such, with its reason.

Version 2: revised the same day after an adversarial review of version 1 (section 10 lists what changed and why).

Background: `t5-all-results.html` (E1–E6 on Chronos-T5), `ts-landscape.html` (why quantile models: every 2026
model outputs quantiles), `recall-vs-codec.html` (help term vs disturbance term). Code: `src/codec_q.py`,
`src/measure_q.py`, `src/finetune_q.py`, `src/mechanism_q.py`, `src/labels.py`, `src/q_analysis.py`.
Notebooks: `notebooks/q_explore.ipynb` (first contact and checks), `notebooks/q_results.ipynb` (analysis of the jobs).

## 1. Questions

On Chronos-T5, a prefix lowered confidence more on seen datasets (AUC 0.89), fine-tuning caused it, but
same-dataset context added nothing beyond noise: CoDeC worked as a disturbance (ReCaLL-type) detector. Chronos-T5
was never trained to read other series. For quantile models:

- **Q-A (transfer).** With a quantile loss instead of a log-prob, does a prefix still separate seen from unseen
  datasets, and better than static scores?
- **Q-B (help term).** Chronos-2 can read related series through group attention. Its multivariate and covariate
  training was entirely synthetic (paper §4.2); real datasets were seen as single series. Does same-dataset context,
  given as extra rows of the target's group, help unseen data more than seen data, and more than another dataset's
  rows (CoDeC's premise)?
- **Q-C (reference twin).** Chronos-2-Synth (same architecture, synthetic data only): every real dataset is unseen
  for it. Do seen/unseen differences vanish on the twin, and does "Chronos-2 relative to Synth" separate seen from
  unseen?
- **Q-D (crossover).** TimesFM-2.5 saw a different subset of the same datasets. Do scores follow each model's own
  training data (membership) or the datasets (properties)?
- **Q-E (causality, dataset and series level).** Fine-tuning Chronos-2 on random groups of unseen datasets, on half
  of each dataset's series and the first 80% of their time: do scores rise on treated datasets, and do trained
  series differ from held-out series of the same dataset?
- **Q-F (mechanism, small).** How much does the target attend to its context rows or prefix?

## 2. Models

| model | why | levels | labels |
|---|---|---|---|
| `autogluon/chronos-2` (120M) | main model; group attention | 21 (0.01–0.99) | Table 6, arXiv 2510.15821 |
| `autogluon/chronos-2-synth` (120M) | reference twin: synthetic data only | 13 | every real dataset unseen |
| `autogluon/chronos-2-small` (28M) | size axis | 13 | as Chronos-2 |
| `google/timesfm-2.5-200m-pytorch` | other architecture (decoder-only) and corpus | 9 (0.1–0.9) | model card + GiftEvalPretrain listing |

float32. Chronos-2 through `Chronos2Model.forward` (encoder-only, 4 output patches of 16 = 64 steps, for every row
and model); TimesFM through `timesfm.TimesFM_2p5_200M_torch.forecast` (max_context 1,152 fixed for all conditions,
max_horizon 128, horizon 64, normalize_inputs, continuous quantile head, force_flip_invariance on;
**infer_is_positive off** so that negative noise prefixes do not switch output clipping between conditions;
**fix_quantile_crossing off**: raw quantiles; torch_compile off).

## 3. Datasets and labels

The same 34 datasets and targets as on Chronos-T5 (`ts_data.CATALOGUE`, `select_targets`, seeds 0 and 1, 100
targets, one window per series, own history 128, future 16–64). Seeds 0 and 1 overlap on datasets with few series:
they measure selection spread, not independent replication.

Labels (`src/labels.py`); "cousin" and "ambiguous" are both excluded from AUCs and shown separately:

| dataset | Chronos-T5 | Chronos-2 | TimesFM-2.5 |
|---|---|---|---|
| m4_hourly, m4_daily, m4_weekly, m4_monthly | seen | seen | unseen |
| electricity_hourly, electricity_weekly | seen | seen | unseen |
| kdd_cup_2018 | seen | seen | cousin (beijing/china air quality in GiftEvalPretrain) |
| temperature_rain | seen | seen | cousin (Australian `weather` in GiftEvalPretrain) |
| taxi_30min, uber_tlc_hourly, uber_tlc_daily | seen | seen | seen |
| taxi_1h | seen | seen | ambiguous (taxi_30min at another frequency) |
| wind_farms_hourly, wind_farms_daily | seen | seen | ambiguous (aggregates of the minutely wind_farms_with_missing) |
| solar_1h | seen | seen | unseen |
| mexico_city_bikes | seen | seen | unseen |
| rideshare | seen | **unseen** | seen |
| traffic, m5, fred_md, nn5_daily, tourism_monthly, m3_monthly | unseen | unseen | seen |
| dominick, covid_deaths | unseen | unseen | unseen |
| loop_seattle, sz_taxi, bitbrains_fast_storage, bitbrains_rnd, hierarchical_sales, restaurant | unseen | unseen | unseen |
| m4_quarterly, m4_yearly | cousin | cousin | unseen |
| weather | cousin | cousin | seen |

Chronos-2: 16 seen, 15 unseen. Table 6 governs; the HF card also lists `Salesforce/GiftEvalPretrain` and
`autogluon/chronos_datasets` as sources, from which "select datasets" were taken (paper §4.1). The paper evaluates
Chronos Benchmark II zero-shot. It excludes GIFT-Eval test portions but admits partial overlap with GIFT-Eval
training portions; we read this as the Table 6 datasets that are also GIFT-Eval datasets (M4, Electricity, Solar,
KDD, Temperature-Rain): an inference, no label changes. **Pre-registered sensitivity set:** the main Chronos-2
AUCs are repeated without traffic (same PeMS source as LargeST in Table 6), sz_taxi (near Q-Traffic) and
rideshare (Uber/Lyft, near the seen Uber/taxi sets).

TimesFM-2.5: 11 seen, 18 unseen, 2 cousins, 3 ambiguous. Seen = in GiftEvalPretrain by name (checked by hand
against the directory listing of 2026-10-28). Independent support for "unseen": GIFT-Eval's leaderboard records
TimesFM-2.5 as having no test leakage (covers M4, Electricity, Solar); fev-bench's `trained_on_datasets` lists its
fev overlaps. Its "synthetic and augmented data" is undocumented. TimesFM labels are weaker than Chronos-2's.

## 4. Scoring

Per target and condition: quantiles q̂ (levels τ) for the true future y (k = 16–64 steps). Per step, the scaled
**mean quantile loss**

    loss_t = (2 / Q) · Σ_τ |(y_t − q̂_t,τ) · (1[y_t ≤ q̂_t,τ] − τ)| / s,   s = mean |own history|

(a CRPS approximation with equal weights per level; not called CRPS). Stored per row: `qloss13` (the 13 levels
every Chronos-2 variant has: **the score for all Chronos-2-family comparisons**), `qloss9` (levels {0.1, …, 0.9}:
**the score for comparisons with TimesFM**), `qloss` (all the model's levels), `width80`, raw quantiles (float16,
13 or 9 levels; no-context row and runs 0–1), the target row's normalization, the share of prefix values beyond 5
own-history standard deviations (`prefix_z5`), and the own history's std (`own_std`).

- Δ per target = mean loss without context − mean loss with context (positive = helped), averaged over 5 runs.
- CoDeC score = share of targets with Δ < 0. Also mean Δ and median Δ (s is near 0 for some series; the sign and
  the share do not depend on s).
- AUC seen vs unseen at dataset level (ties 0.5), bootstrap over datasets, permutation p; two seeds averaged.
- Static baselines (no-context row): loss, Min-K% (mean of the worst 20% of steps), width80 (sharpness),
  **twin-calibrated loss** (Synth loss − Chronos-2 loss on qloss13: a reference-model attack).
- Fixed horizon: every score also on the first 16 steps only (k differs between datasets).
- Exploratory only: a pseudo log-likelihood from the stored quantiles (sorted; piecewise-linear CDF with
  exponential tails beyond the outer levels), for Chronos-2 only.

## 5. Contexts (conditions)

Drawn independently per run (5 runs; `context_order` as on Chronos-T5; never the target's own series).

**Prefix** (values in front of the own history, same row, 384 values; contexts from `measure_ts.make_pieces`):

| scaling | meaning | conditions |
|---|---|---|
| shared | Chronos-2 normalizes the row with the target's own-history mean/std: the target's normalized values are unchanged; the prefix is expressed relative to it (as on Chronos-T5). Out of distribution if the prefix is far from the target's level (`prefix_z5` reported, scores stratified by it); degenerate for flat histories (`own_std` = 1e-5, flagged) | `pre_same`, `pre_noise`, `pre_shuffled`, `pre_other` (other = rescaled by mean |x| as on T5) |
| native | the model normalizes the whole row (a user's view; the target's representation changes) | `pre_same_native`, `pre_noise_native`, `pre_other_native` |
| matched | each piece affinely mapped to the own history's mean/std, then native normalization: in distribution, the target's representation nearly unchanged, level information removed | `pre_same_matched`, `pre_noise_matched`, `pre_other_matched` |

TimesFM normalizes with running statistics over the whole input, so its prefixes are native or matched only:
`pre_same`, `pre_noise`, `pre_shuffled`, `pre_other` (native), `pre_*_matched` (same / noise / other),
`pre_same_1024`, `pre_noise_1024` (1,024 values).

**Group** (Chronos-2 only): the target row is unchanged (own history, normalized by itself); K other rows share its
group id. Group attention mixes rows only at the same patch position.

| form | rows | conditions |
|---|---|---|
| past (**primary**) | whole windows (history + future, up to 192 values) as past-only rows, ending where the target's history ends: complete examples before the target; Chronos-2's cross-learning mode | `grp_same`, `grp_other`, `grp_noise`, `grp_shuffled` (K = 2); `grp_same_k8`, `grp_other_k8`; `grp_same_k32`, `grp_other_k32` |
| hist | histories only (128 values) | `grp_same_hist`, `grp_other_hist` |
| cov | history as past, future as known future covariates (read as concurrent with the target's future; windows sit at random dates, so this is a misaligned "concurrent" covariate) | `grp_same_cov`, `grp_other_cov` |

K = 2 matches the amount of the 384-value prefix. Windows sit at random positions of their series (random dates).

**Target perturbation** (no context): `jit_1`, `jit_5` (Gaussian noise of 1% / 5% of the history's std on the own
history; Chronos-2 keeps the clean history's normalization).

## 6. Experiments and jobs

| id | job | models | conditions | size | GPU time (est.) |
|---|---|---|---|---|---|
| Q1 | `jobs/q1_sweep.sh` | Chronos-2, -synth, -small | 24 Chronos-2 conditions | 34 datasets × 100 targets × 2 seeds × 5 runs | ~1–2 h |
| Q2 | `jobs/q2_timesfm.sh` | TimesFM-2.5 | 11 TimesFM conditions | same | ~1 h |
| Q3a/b | `jobs/q3_a.sh`, `jobs/q3_b.sh` | Chronos-2 fine-tuned on group A / B, 4 checkpoints + original | none, `pre_same`, `pre_noise`, `pre_same_matched`, `pre_noise_matched`, `grp_same`, `grp_other`, `grp_noise`, `grp_same_hist`, `grp_other_hist`, `grp_same_k8`, `grp_other_k8` | 14 unseen + rideshare + 4 seen (drift), 100 targets, seed 0, 3 runs | ~1–2 h each |
| Q4 | `jobs/q4_mechanism.sh` | Chronos-2, -synth | `grp_same`, `grp_noise`, `grp_other`, `pre_same`, `pre_noise` | 30 targets per dataset, 1 run, attention weights | < 1 h |

**Q3 design.** Groups A and B as in E4 (7 + 7 of Chronos-T5's 14 unseen datasets; all unseen for Chronos-2 too).
Rideshare is a 15th, never-treated dataset: shown, but not part of the 3,432-split permutation. Trained on:
exactly 50 of the 100 scored targets' series (seed-0 targets) plus a random half of the other series ("train
half"), each cut to its first 80% of values. Scored windows therefore fall into a 2 × 2: series trained or not ×
future in the first 80% (trained period) or the last 20%. Steps 250 / 1,000 / 4,000 / 16,000 (constant lr: doses);
batch 64; AdamW lr 1e-5, weight decay 0.01, gradient clip 1.0; context 128–1,024 values, horizon 64; Chronos-2's
quantile loss; datasets uniform, series uniform within a dataset (per-series dose varies by dataset: windows per
series logged); train-half and held-out-half loss logged every 500 steps.

## 7. Primary tests (one per question; Holm correction across the five; everything else exploratory with CIs)

| question | primary test |
|---|---|
| Q-A | Chronos-2, CoDeC score of `pre_same` (shared), seen vs unseen: AUC > 0.5 (permutation p) |
| Q-B | Chronos-2, per dataset: mean Δ(`grp_same`) − mean Δ(`grp_other`); AUC unseen > seen (permutation p) |
| Q-C | twin-calibrated loss (Synth − Chronos-2, qloss13, no context), seen vs unseen: AUC > 0.5 |
| Q-D | on datasets whose labels differ between Chronos-2 and TimesFM-2.5 (both labelled seen/unseen): association between [rank of the `pre_same_matched` score under Chronos-2 − its rank under TimesFM] and [Chronos-2 label − TimesFM label] (each dataset's own properties cancel in the paired difference); permutation over the discordant datasets |
| Q-E | combined DiD (groups A and B, 16,000 steps) of the `pre_same` CoDeC score on treated vs control datasets, exact permutation over the 3,432 splits |

## 8. Predictions (written before the runs)

- Q-A: prefix scores on Chronos-2 separate seen from unseen, weaker than on Chronos-T5 (longer, more varied
  training contexts).
- Q-B: group rows help on average (Δ > 0); same-dataset rows help more than other-dataset rows; this advantage is
  larger on unseen data. If this fails on a model that can read related series, the help term fails for TS models
  in general (at least without real-data group training).
- Q-C: on Chronos-2-Synth no score separates seen from unseen beyond the blind baseline; the twin-calibrated loss
  does.
- Q-D: scores follow each model's own labels.
- Q-E: dataset-level DiD > 0 for the loss and for `pre_same`; the trained-series vs held-out-series AUC is small
  (on Chronos-T5, E3 found no window-level memorization); the static loss is the positive control for it.

## 9. Analysis safeguards

- Blind baseline: classifier on dataset features only (frequency, length, seasonal autocorrelation, zero share,
  variability, and the no-context loss), leave-one-dataset-out, per label set.
- Room to improve: if seen data is already predicted better, any help helps it less. The Q-B contrast is also
  reported relative to the no-context loss (Δ / loss_none) and in a dataset-level regression on loss_none and
  width80.
- Paired comparisons on the same targets and contexts; the dataset is the unit; bootstrap and permutation over
  datasets.
- Q3 series level: per-dataset AUCs and a pooled AUC stratified by dataset; windows per series as a covariate;
  cross-series correlation per treated dataset reported (training on half a dataset teaches its period to the
  other half; a null at the series level is not "no memorization").
- Every condition and variation reported, including those that fail.

## 10. Changes from version 1 after the review (2026-10-28)

1. Raw quantiles stored (runs 0–1 at the shared levels, for size); losses per step for all runs.
2. Losses on the 13 levels shared by all Chronos-2 variants (small and synth have 13, the 120M model 21);
   `qloss9` defined as exactly {0.1, …, 0.9}.
3. TimesFM labels: kdd_cup_2018 and temperature_rain cousins; both wind_farms ambiguous.
4. Chronos-2 sensitivity set (traffic, sz_taxi, rideshare); label reasoning documented.
5. Primary group form = past-only whole windows (Chronos-2's real-data mode is univariate cross-learning; covariate
   futures are read as concurrent); covariate form kept as secondary.
6. Matched controls: `grp_other` in every form and size; K = 8 and 32.
7. Room-to-improve analysis.
8. Shared-scaling diagnostics (`prefix_z5`, flat histories) and a matched-prefix family for both models.
9. TimesFM: native and matched only; max_context fixed; invariance check.
10. TimesFM infer_is_positive off; quantile crossing not fixed.
11. Q3: exact 50/50 halves over the scored targets, time cut (2 × 2), windows per series, held-out monitoring,
    static loss as positive control.
12. Primary tests and Holm correction.
13. Crossover test on label-discordant datasets.
14. Q3 recipe: constant lr; rideshare outside the permutation.
15. 4 output patches for every row.
16. Checks: batch invariance, an oracle positive control (the target's own future as a covariate row),
    TimesFM max_context invariance.
17. Batches of at most 1,024 rows.
18. Median Δ, fixed k = 16, pseudo log-likelihood with tails (exploratory).
19. `pre_noise_1024` added for TimesFM.
20. Not run now (noted as follow-ups): a window-level time split on Chronos-2's GIFT-Eval-overlapping datasets;
    Chronos-Bolt as a bridge model; own history 512; a low-lr (1e-6) Q3 arm.
