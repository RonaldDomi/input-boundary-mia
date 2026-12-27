# CoDeC as on text: no own history (plan, NH1)

Fixed 2026-11-09, before any score. Rules as in earlier plans: every condition is reported, nothing is chosen after
seeing the separation, changes are written down with their reason.

## Why

Every time-series run so far gave the model the target's own history (128 values) in front of the scored future:
`[prefix][history] -> future`. Text CoDeC (and our text reproduction) scores the target cold: `[target]` vs
`[context][target]`, only the first 10 tokens skipped. The history choice (docs/point1-target.html, 16 Oct) was
made for the encoder-decoder architecture and by the analogy "history = the 10 skipped tokens", which was then
stretched to 128 values. With 128 values of its own past the model already knows the target's level and rhythm, so a
context can hardly *help*; only disturbance is left. That may explain our main negative finding (CoDeC's help term
at chance, E2/E4/Q-B). This experiment runs the faithful version on Chronos-T5, whose decoder can score a target from
its first value with teacher forcing (true previous values fed in), exactly as a text model.

## Design

Revised 2026-11-09 before any score (with Ronald): datapoints as CoDeC's samples, the excluded small datasets added,
the first 64 values of a datapoint as the target, Chronos-T5-small only for this first run.

- **Model:** Chronos-T5-small. (Chronos-T5-large and the E4 checkpoints follow if this run is informative.)
- **Datapoints** (CoDeC's samples; CoDeC cuts a continuous book into 600-character chunks, we cut a series): per
  series, the held-out tail H is cut and the first 64 values are skipped (never a training target for Chronos), then
  the rest is cut into consecutive pieces of 512 values; every piece of at least 100 values is a datapoint.
- **Targets:** up to 100 datapoints per dataset at random (target seeds 0 and 1) among those whose first 64 values
  are all observed and not constant. The target = the datapoint's **first 64 values**, all scored, no skip.
  Several targets can come from one series.
- **Datasets (39):** the 34 core datasets minus electricity_weekly, wind_farms_daily, m3_monthly and
  hierarchical_sales (fewer than 30 usable target datapoints), plus 9 small datasets now usable
  (`ts_data.SMALL_CATALOGUE`): pedestrian_counts (seen, in-domain), ercot, exchange_rate, australian_electricity,
  ett1, ett2, m_dense, bizitobs_service, saugeenday (unseen). Chronos-T5 labels: 16 seen, 20 unseen, 3 cousins.
  Datasets with 30–99 target datapoints (nn5_daily 41, ett1 34, ett2 34, saugeenday 47) are kept and also reported
  without them. Still out (fewer than 30): jena_weather, us_births, bizitobs_application, bizitobs_l2c, and every
  short-series dataset (cif_2016, M1, NN5-weekly, tourism-quarterly, hospital, car_parts).
- **Context:** one other datapoint of the dataset, whole (100–512 values; S4: its last 502), at random; never the
  target's own datapoint or its direct neighbours in the same series (within 512 values). In single-series datasets
  it comes from another part of the same series (as CoDeC's chunks of one book); the share is recorded
  (`ctx_same_series`). Seeded by (dataset, seed, run, target).
- **Conditions** (5 runs = 5 different context samples):
  - `same`: that datapoint;
  - `other`: one datapoint of another dataset (the next dataset in the list), rescaled so that its mean |value|
    equals the same-dataset context's (a foreign shape at a same-dataset level);
  - `noise`: Gaussian noise with the same-dataset context's mean and std (missing positions kept);
  - `shuffled`: the same-dataset context with its observed values in random order.
- **Scale** (Chronos-T5 bins values / scale into 4,096 tokens; the scale decides the target's tokens). One scale per
  target and run, identical with and without context, so the target's tokens never change:

| Version | History | Scale | Without context, the encoder holds |
|---|---|---|---|
| S1 | 0 | target: mean \|value\| of the scored target values | only the end token |
| S2 | 0 | dataset: median over all series of the dataset of their mean \|value\| (trained part) | only the end token |
| S3 | 0 | context sample: mean \|value\| of the run's same-dataset context datapoint (also used without context and for other/noise/shuffled in that run) | only the end token |
| S4 | 10 | Chronos's own: mean \|value\| of the 10 values before the datapoint | the 10 history values |

  S3's scale changes per run, so its no-context score is computed per run.

- **Stored per row:** per-step log-probs of the target (all steps), the scale, the number of context values, the
  share of context values and of target values clipped at the bin edges (±15 × scale).

## Hypotheses (written before any score)

CoDeC's prediction: on unseen datasets, same-dataset context *helps* (Δ > 0), more than other-dataset context or
noise; on seen datasets it does not (Δ ≤ 0); the share score separates seen from unseen.
Our earlier (history-based) finding predicts the opposite: every context hurts, familiar data more; the help term at
chance.

Expected pattern across versions: help most likely in S2 and S3 (the level is not given away), least likely in S1
(the target's level is in its tokens) and S4 (own history again, if short).

**Primary family (Holm across the 4 versions), Chronos-T5-small (this run; T5-large later), seen (16) vs unseen (20):**
- H-help: help term per dataset = mean over targets of (Δ_same − Δ_other) and of (Δ_same − Δ_noise); AUC unseen >
  seen (CoDeC: the help is larger on unseen data). One-sided permutation over labels. Reported for both contrasts;
  the primary is same − other.

**Secondary family (Holm across the 4 versions):**
- H-share: share score (share of targets with mean Δ_same < 0), AUC seen > unseen.
- H-E4: on E4, difference-in-differences of the help term and of the share score (trained group vs control), exact
  permutation over the group splits, as in E4. Fixed 2026-11-09 before the E4 run: m3_monthly (group A) and
  hierarchical_sales (group B) have no usable datapoints, so the groups are 6 + 6 datasets and the exact test runs
  over all C(12,6) = 924 splits (minimum p = 2/924).

**Descriptive:** mean Δ per condition on seen and unseen (does any context help unseen data, i.e. Δ > 0?), the same
on Chronos-T5-small, clipping per version, the skip-10 variant (computed from the stored steps), targets with more
than 20% clipped target values excluded as a sensitivity check.

## Jobs

`jobs/nh1_small_s1.sh` … `s4.sh` (one per scale version, run in parallel); outputs `outputs/nh1_small_s<k>/`.
Code: `src/measure_nohist.py`. The no-context row is the end token only (S1–S3), checked in the smoke test, as are:
the target's tokens identical in every condition, batched = single-pass scoring, targets = first 64 values of their
datapoint, S4's history = the 10 values before it, contexts never the target's own datapoint or a neighbour.

## Results (2026-11-09, jobs 648–651; `outputs/nh1_analysis/report.txt`)

Chronos-T5-small, 39 datasets. Pre-registered tests: no effect in any scale version.
- Help term (same − other), AUC unseen > seen: 0.49 / 0.51 / 0.51 / 0.46 (S1–S4), Holm p = 1.0 everywhere.
- Share score, AUC seen > unseen: 0.50 / 0.51 / 0.53 / 0.55, Holm p = 1.0.
- Every context hurts almost every target (share of targets hurt by same-dataset context 0.79–0.98; it helps on
  average on only 3–5 of 20 unseen and 3–5 of 16 seen datasets).
- Same-dataset context hurts clearly less than other-dataset context (+0.2 to +0.4 log-prob per value) or noise
  (+0.4 to +0.9), but equally on seen and unseen data.
- Unchanged without the 30–99 datasets, with the first 10 values skipped, and without heavily clipped targets.

## Second run (2026-11-09, before any of its scores): Chronos-T5-large and E4

- `jobs/nh1_large_s1..s4.sh`: Chronos-T5-large, the same 39 datasets and four versions; same tests (Holm across the
  4 versions) on T5-large as the confirmatory model.
- `jobs/nh1_e4.sh`: Chronos-T5-small and the E4 checkpoints (group A, B at 16k steps), 16 datasets, four versions.
- Jobs now set `OMP_NUM_THREADS=8` (and MKL/OpenBLAS): jobs do not inherit the workspace's thread setting, and the
  first run spent 40–117 s per dataset outside the model (about 2 s inside it). No effect on numbers.
- From the first run (figure notebook `notebooks/nh1_fig1.ipynb`): single targets can look exactly like CoDeC's
  Figure 1 (seen falling, unseen rising) while the dataset-level score says the opposite; only dataset-level numbers
  count.

## Results of the second run (2026-11-09, jobs 652–656; `outputs/nh1_analysis/report_large.txt`, `report_e4.txt`)

- Chronos-T5-large, 39 datasets: help term AUC 0.49 / 0.51 / 0.50 / 0.43 (S1–S4), Holm p = 1.0; share score AUC
  0.50 / 0.55 / 0.56 / 0.62, Holm p ≥ 0.43. The same null as on the small model; S4 (10 own values) is the only
  version leaning toward separation (0.62, p 0.11).
- E4 (randomized fine-tunes, 6 + 6 datasets, exact test over 924 splits): no effect of training on the help term
  (p ≥ 0.48) or the share score (p ≥ 0.13, S4 lowest) in any version. Fine-tuning makes every context hurt less
  (+0.23 to +0.33 in Δ_same on trained and control datasets alike), so the change is not specific to the trained data.

## S5: independent scales (added 2026-11-09, before any S5 score)

Chronos-T5-small, the same 39 datasets, targets, contexts, conditions and tests as S1–S4. The only change: the target
is binned with its own scale (as S1) and **every context with its own scale** (mean |value| of that context), as each
text sample is tokenized on its own. No context value is clipped by the target's size, and the level mismatch between
context and target is removed. Reported on its own (not in the Holm family of S1–S4).
Prediction (written now): again no separation (help term and share score AUC near 0.5), since S1–S3 handled the
scale three ways with the same null and the prefix's identity barely matters; the first-value jump should shrink.

### S5 result (2026-11-09, job 664)

Against the written prediction, S5 separates somewhat: share score AUC 0.68 (p 0.032; 0.75 without the first 10
values, 0.62 without the 30–99 datasets), help term AUC 0.64 (p 0.073, same − noise 0.55). Every context still hurts
almost every target (share 1.00 seen / 0.98 unseen); the separation comes from *how much*: median Δ_same −0.39 on seen
vs −0.23 on unseen datasets (the disturbance pattern, now without own past). S5 was added after S1–S4 were seen, so it
is exploratory (one of five scale versions); it needs confirmation on Chronos-T5-large and on the E4 checkpoints.

## NH2: final T5-small run and E4 with S5 (pre-registered 2026-11-12, before any NH2 score)

Draft, reviews and reasoning: `docs/nh2-plan-draft.md`, `docs/composite-datasets.html`; local evidence:
`outputs/nh1_analysis/composite/report.txt` (independently re-computed). Jobs: `jobs/nh2_small_s5.{json,sh}`,
`jobs/nh2_e4_s5.{json,sh}`, configs written by `jobs/make_nh2_configs.py`; code checks `src/check_nh2_contexts.py`.

**Goal.** Test whether CoDeC-style dataset-level membership inference works on Chronos-T5-small in CoDeC's own setup,
and whether what it detects is training membership rather than dataset properties.

**Post-hoc choices, listed openly.** All were made after seeing NH1: scale version S5; the first target value left
out; the share score as primary (NH1's pre-registered primary was the help term); the part definitions for composites
(inspected before this plan). NH2 is therefore the clean main run of an exploratory finding, not an independent
confirmation, and for small datasets seed 2 re-selects the same targets NH1 used (new procedure, not new data). Only the
7 added datasets and E4 are new evidence.

**Scoring (both runs).** Scale S5; one datapoint of context in front (CoDeC n = 1), 5 seeds, Δ averaged over the seeds;
up to 1,000 targets per dataset (target seed 2, one draw; all usable targets if fewer; a dataset needs ≥ 30); all 64
log-probs stored. Conditions: `same` (global: another datapoint from anywhere in the named dataset, CoDeC as written),
`same_part` (another datapoint from the target's metadata part; for m4_daily/weekly/monthly/quarterly/yearly by domain,
kdd_cup_2018 by pollutant, weather by quantity, m5 by product category, rideshare by provider; fewer than 5 eligible
datapoints → the global context, flagged), `other` (a datapoint of a fixed partner dataset from another source family,
seeded draw), `noise`, `shuffled`.

**Main run, datasets.** NH1's 39 (16 seen, 20 unseen, 3 siblings) + 7 added (seen: electricity_15min and
london_smart_meters, both Chronos in-domain with held-out tails 24 and 48, fixed today in ts_data; ushcn_daily and
wiki_daily_100k, pretraining-only; unseen: favorita_sales, pems08, boom_hourly) + 4 "twins" (2026 data of seen sources:
wiki_pageviews_2026, era5_2026, nyc_taxi_2026, ecobici_2026), reported separately. AUC sets: 20 seen vs 23 unseen.
"Seen" for pretraining-only datasets means "in the corpus" (Chronos sampled datasets with weights and through TSMixup),
not that every target was trained on.

**Main run, primary (H-NH2).** Share score (share of targets with seed-averaged Δ_same < 0, first value left out,
global contexts) is higher for seen than unseen named datasets: AUC, one-sided label-permutation test (100,000
permutations, fixed seed), α = 0.05. Global contexts are primary because matched contexts exist for 5 seen but only 1
unseen dataset in the AUC set, so making them primary would change the procedure with the label.

**E4 run, co-primary (H-E4-S5).** Base model and the E4 copies (group A / group B, 16,000 steps), NH1-E4's 16
datasets; on the 12 group datasets x = score(A copy) − score(B copy), signed + for group A, − for group B; statistic
mean x; exact test over the 924 splits, **one-sided** (only training raising the score supports membership).
Two scores, Holm over the two: the share score (as above) and the mean Δ_same (first value left out; continuous,
because base shares are ≥ 0.9 on 9 of 12 group datasets). Power is limited (one-sided ≈ 0.54 at a true effect of 0.2
in share, ≈ 0.84 at 0.3).

**Decision rule (written now).** The claim "the score detects training membership on Chronos-T5-small" needs H-NH2 and
H-E4-S5 to succeed and the confound checks below to point the same way. H-NH2 alone supports only "the score is
associated with the training label". Interpretations: E4 positive → the score follows training; E4 null despite
16,000 steps of direct exposure → the main-run AUC more likely reflects dataset properties; E4 negative → the score
tracks something other than CoDeC's mechanism.

**Confound checks (pre-declared, reported with p-values, Holm within this family).** (1) AUC among uniform datasets
only (grouping rule of `src/nh1_composite_analysis.py`); (2) one score per source family (families as
`jobs/make_nh2_configs.py`); (3) without targets whose context came from their own series.

**Secondary and descriptive (exploratory, unadjusted).** Matched contexts where available (option B) and the matched −
global difference per composite; all 64 values; CoDeC's skip-10; median Δ_same as a continuous score; help term
(Δ_same − Δ_other); plain loss (no-context log-prob) as a baseline; per-part scores; M4 siblings next to the seen M4
frequencies; the 7 added datasets alone (4 vs 3: only perfect separation can reach p < 0.05); twins vs their seen
sources (CoDeC A.5.4 expects related data to score high); share against a persistence measure (lag-1 autocorrelation
of the scaled target); a bootstrap over targets of the AUC; without datasets with < 100 targets.

**Outliers.** Nothing is excluded after seeing results, on either side (e.g. seen m4_daily, unseen nn5_daily).

**Scope.** Chronos-T5-small only; T5-large and other sizes later with the same setup.

### NH2 results (2026-11-12, jobs 1090 and 1091; `outputs/nh2_analysis/report_main.txt`, `report_e4.txt`)

- **H-NH2 supported:** share score AUC 0.763 (20 seen vs 23 unseen), one-sided p 0.0015; bootstrap over targets
  0.73–0.78. All three confound checks hold (Holm): uniform datasets only 0.80 (p 0.003), one score per source family
  0.72 (p 0.017), without own-series contexts 0.74 (p 0.009). Plain loss does not separate (0.48). Matched contexts
  0.75; skip-10 0.74; all 64 values 0.67; help term 0.69; the 7 added datasets alone 0.67 (4 vs 3, p 0.31).
  Persistence of the targets does not explain the share (Spearman −0.13, 43 datasets).
- **H-E4-S5 not supported:** share score effect +0.13 (p 0.10), mean Δ_same +0.17 (p 0.057), Holm 0.11 for both.
  The effect is not specific to training: the group-A copy makes contexts help on almost every dataset, trained or not
  (e.g. traffic 0.99 → 0.007 hurt, but also loop_seattle 0.82 → 0.002, never trained by it); inside group A the trained
  copy is hurt *less*, opposite to CoDeC's prediction; the group-B copy barely moves. As with S1–S4, fine-tuning changes
  how the model uses any context rather than marking its training data.
- **By the decision rule written before the run:** the score is associated with Chronos's training label on
  Chronos-T5-small, robustly to composition, source families and own-series contexts, but the controlled test does not
  show that it follows training; the main-run AUC therefore more likely reflects dataset properties correlated with the
  label (or exposure effects that fine-tuning does not reproduce). Seen m4_daily (0.07) and unseen nn5_daily (0.05)
  remain the extremes; the 2026 twin of wiki (0.64) scores lower than its seen source (0.96), the NYC taxi and Ecobici
  twins score like their sources (1.00).

### NH2 on the other Chronos-T5 sizes (2026-11-12/13, jobs 1095–1097; `outputs/nh2_analysis/report_main_{mini,base,large}.txt`)

CoDeC's setup only, the same 50 datasets, targets, contexts and partners as the small run (contexts: normal,
same-part, other-dataset). Same pre-registered analysis (`src/nh2_analysis.py main <size>`).

| Size | Parameters | Primary AUC (p) | Uniform only | Per source family | No own-series | Loss baseline |
|---|---|---|---|---|---|---|
| mini | 20 M | 0.73 (0.005) | 0.75 | 0.74 | 0.71 | 0.47 |
| small | 46 M | 0.76 (0.0015) | 0.80 | 0.72 | 0.74 | 0.48 |
| base | 200 M | 0.79 (0.0004) | 0.83 | 0.77 | 0.77 | 0.50 |
| large | 710 M | 0.82 (0.0001) | 0.85 | 0.80 | 0.82 | 0.50 |

- The association repeats in every size and grows with size; all confound checks hold in every size (Holm ≤ 0.024);
  plain loss never separates (0.47–0.50). Bootstrap over targets: mini 0.71–0.75, large 0.79–0.83.
- Datasets keep their place across sizes (Spearman of the per-dataset share 0.72–0.91). The gain with size comes
  mostly from unseen datasets being hurt less often in large (ett1 −0.18, loop_seattle −0.16, ett2 −0.15).
- All sizes share Chronos's training corpus, so the consistency across sizes cannot separate dataset properties from
  training; the E4 result (small) still applies: the score did not follow training when only training changed.

### E4 dose-response with S5 (pre-registered 2026-11-13, before any of its scores)

The E4 checkpoints after 250, 1,000 and 4,000 steps (both groups; no new fine-tuning), scored exactly like the
16,000-step test (`jobs/nh2_e4_doses_s5.{json,sh}`: same 16 datasets, targets, contexts; conditions normal, same-part,
other-dataset). Question: does a small amount of training raise the score on the trained datasets before fine-tuning
changes the model's use of any context, as it does at 16,000 steps? Test per dose: the H-E4-S5 test (share score and
mean Δ_same, one-sided, exact over 924 splits); Holm over the 3 new doses × 2 scores. Descriptive: each copy's change
vs the original model on its own group and on the other group, per dose (`src/nh2_analysis.py e4_doses`).
Support for "the score follows training" needs at least one dose significant after Holm **and** the trained copy's
change on its own group above its change on the other group.

#### Result (2026-11-13, job 1130; `outputs/nh2_analysis/report_e4_doses.txt`)

Not supported by the pre-registered rule: no dose is significant after Holm (smallest Holm p 0.175, mean Δ_same at
1,000 steps). The effect grows with training (share score +0.02 / +0.06 / +0.12 / +0.13 at 250 / 1,000 / 4,000 /
16,000 steps) and points the CoDeC way at every dose *relative to the other group*: copy B's own group rises slightly
(+0.02 to +0.03) while its other group falls (−0.01 to −0.11); copy A falls everywhere, but less on its own group
(−0.09 / −0.14 / −0.33 / −0.46) than on the other (−0.09 / −0.19 / −0.46 / −0.61). The relative signal is therefore
small, consistent and dose-dependent, but buried under a general change in how the fine-tuned model uses any
context, and 12 datasets cannot resolve it.
