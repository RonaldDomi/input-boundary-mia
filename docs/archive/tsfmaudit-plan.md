# CoDeC-TS vs TSFMAudit: comparison plan

Version 1, fixed 2026-10-30 before any score of either method was computed on this pool. Version 0 (same day) was
reviewed by three adversarial reviews (a "TSFMAudit author" review, a statistics review, a strategy review); section
11 lists what changed. Rules as in `codec-t5-defaults.md` and `quantile-plan.md`: every condition is reported,
nothing is chosen after seeing the seen/unseen separation, and later changes are reported with their reason.

## 0. TSFMAudit, as released

TSFMAudit (Li et al. 2026, arXiv 2605.26161; github.com/kkevin117/TSFMAudit, commit 81d16dfa, no licence file) is
the only published contamination auditor for time-series foundation models.

**Reported numbers.**
- Table 2, Model-MACRO over 6 models, FP-0 threshold, "All Ref": MCC 0.125, Macro-F1 0.521, balanced accuracy 0.603.
- No Ref: MCC 0.032.
- AUROC appears only in Fig. 3, read off the vector bars: No Ref 0.615, All Ref 0.695, All Ref+Det 0.712.
- No per-model AUROC is reported. Per-model MCC appears only in Fig. 6, and every value's error bars include 0.

**Pool, as reconstructed by us** (`metadata/tsfmaudit_pool.csv`, `src/ta_pool.py`; series counts match for all 137
datasets).
- 20 GIFT-Eval datasets + 117 GIFT-Eval-Pretrain directories.
- Per dataset: the first 50 valid rows in file order.
- Window: the first 152 values, i.e. context `s[:128]` and target `s[128:152]`.
- Multivariate rows are flattened, so variate 0 comes first.
- 63 of the 137 are ERA5/CMIP6 climate years.
- 160 of the 6,804 series have a flat history (std < 1e-6). They sit mostly in cdc_fluview_ilinet, electricity/H,
  m5, temperature_rain, weather and wind_farms, and 155 of them also have a flat target.
- This is a best reconstruction: we sort shards and skip cache files, while their loader uses an unsorted glob.

**Labels (Table 7).** They come from name matching in their code, and their label code reproduces Table 7 exactly.
Against the documentation:
- **Chronos/Bolt**
  - Zero-shot by the Chronos paper's Benchmark II but labelled leaked: covid_deaths, fred_md, m5, nn5_daily,
    tourism_monthly, weather.
  - m4_quarterly/m4_yearly are also Benchmark II, but they come from the same source as seen M4 frequencies, so they
    are "uncertain" (E3: the signal is about the source).
  - Trained on but labelled clean: kdd_cup ×2, temperature_rain, london_smart_meters, rideshare, wind_farms.
- **TiRex**: its paper's Table 5 (Chronos datasets) and Table 6 (41 GiftEvalPretrain datasets) list its training
  data, so those datasets are seen. A review suggested they rest only on a card tag: they do not.
- **TimesFM-2.0**: about 79 datasets missing from Table 7 are on its model card's list.
- **Kairos, Moirai1**: consistent with the documentation.
- **Moirai2**: its 20 "clean" GIFT-Eval datasets may be seen, because it trained on the GIFT-Eval train split.
- **Chronos and TiRex L1 labels are identical**, so their results are not independent replications.

**Released code vs the paper.** We say "differs from the description", not "bug".
- **Chronos-Bolt**: the pipeline is not an `nn.Module`, so only a new random `Linear(768→24)` head trains. The
  backbone stays frozen (`sft_chronos.py:171-176, 225`).
- **ℓ0 is a random head's loss** for Bolt and TiRex (one fixed seed for all datasets). w_t covers the whole
  state_dict, head included.
- **Moirai1**: the encoder call always falls back to a linear head on the raw context.
- **Moirai2**: runs only because RMSNorm broadcasts `[B,128,1]` inputs.
- **TiRex, Kairos, TimesFM**: the backbone is fine-tuned. TimesFM's ℓ0 is its own zero-shot forecast.

**Features and decision.**
- The code uses 13 features per reference; the paper says 6.
- The "All Ref" block selects only the epoch, by MCC of the in-sample logistic-regression scores on calibration.
- The single-reference rows search 25 scores × 11 epochs.
- FP-0 threshold τ = the maximum clean calibration score.
- Family grouping merges only GIFT frequency variants (137 → 135 units). The climate years are not grouped, although
  the paper says related benchmarks are kept together.
- With 30 repeats, Chronos/TiRex/TimesFM test sets hold 24–25 clean and 1–2 leaked datasets.

**Runnability.** `path_config.py` and `requirements.txt` are in the repository (a review said they were missing:
they are not). The probe scripts run with the documented environment variables. `run_main.sh` passes a `--config`
flag the evaluator does not define, so the evaluator is called with explicit flags instead.

**Blind baselines on their labels** (dataset level, no model).

| Labels | Collection (GIFT = 1) | Climate (no = 1) | Tier (GIFT > other pretrain > climate) |
|---|---|---|---|
| Chronos/TiRex L1 | 0.72 | 0.77 | 0.86 |
| TimesFM L1 | 0.74 | – | 0.85 |
| Kairos/Moirai2 | 1.00 | – | – |

A description of the dataset alone matches or beats their published AUROC of about 0.70.

## 1. Questions

- **T-A (their arena).** On their pool, window, labels and split protocol, how does our training-free score compare
  with their method run on the same splits?
- **T-B (validity).** The same with documentation-based labels, their scorer refitted on those labels.
- **T-C (randomized ground truth, the centrepiece).** On controlled contamination (Q3 Chronos-2 checkpoints, E4
  Chronos-T5 checkpoints), does the TSFMAudit probe signal detect the treated datasets, compared with our score?
- **T-D (shortcuts).** How much of each method's AUROC can dataset descriptions alone explain (blind baselines,
  within-stratum AUROC, tier-adjusted analysis)?
- **T-E (cost).** GPU-seconds per dataset for each method.

## 2. Models

**Phase 1** (main env): `amazon/chronos-bolt-base` (their "Chronos"), `NX-AI/TiRex` (torch backend, bf16
recurrence, reported), `google/timesfm-2.0-500m-pytorch` (via transformers; frequency class 0 as in their probe).
Wrappers: `src/ta_models.py`.

**Not compared:**
- Moirai1: their probe never calls the model, so a comparison would be meaningless; reported as "not a valid
  comparison".
- Moirai2 and Kairos: phase 2, only if phase 1 is clean.

## 3. Labels

- **L1**: Table 7 (their terms).
- **L2**: documentation-based, one citation per cell (`metadata/tsfmaudit_pool.csv`, columns `*_doc`).
  - M4 quarterly/yearly and the ERA5 years (WeatherBench is regridded ERA5) are uncertain.
  - Uncertain datasets are excluded from L2. We also report bounds with all of them set to seen and all set to
    unseen.
- TimesFM-2.0 under L2 (where all climate years are seen) is analysed only grouped and stratified.

## 4. Units

The 137 datasets are collapsed into analysis units:
- ERA5 years → 1 unit;
- CMIP6 years → 1;
- LargeST years → 1;
- GIFT frequency variants → 1 per dataset.

That gives 72 units. A unit's label must be the same for all its datasets; otherwise the unit is uncertain.

AUROC primary = unit level (the mean of member datasets' scores, weight 1 per unit). Sensitivity: dataset level with
1/cluster-size weights.

## 5. Our score

**Target.** Own history `s[:128]`, future `s[128:152]` (24 steps), every series of every dataset (their window).

**Prefix.** 384 values = the histories `s_j[:128]` of 3 other series of the same dataset, in `context_order(n, i, run)`
order, never the target's own series.
- Histories only, so no prefix value shares a date with the target's future: the windows of the pool are
  concurrent, and other series' futures would carry correlated answers.
- Datasets with fewer than 4 series cannot fill the prefix; none in the pool (minimum 30).

**Runs.** 5, seeds fixed by `(run, i)` as everywhere.

**Conditions.**
- `pre_same_matched` (**co-primary**): each piece affinely mapped to the own history's mean/std, then the model's
  native normalization. Chosen after Q1, where it was the best of 24 conditions on Chronos-2 (0.80) and did not
  separate on the synthetic-only twin. Q1's pool overlaps this one (m4_*, covid_deaths, …).
- `pre_same_shared` (**co-primary**, Bolt and TiRex only): the row normalized with the own history's mean/std
  (forced). This is the condition pre-registered for Q-A before Q1.
- Controls: `pre_noise_matched` (Gaussian noise with each piece's mean/std, then matched) and `pre_other_matched`
  (histories of 3 series of the next dataset in the pool list, matched). Contrast `same − other`.
- Sensitivity: `pre_same_concurrent_matched` (the other series' full 152-value windows: what a naive design would do).

**Score.**
- Scaled mean quantile loss over the levels 0.1–0.9, scale = mean |own history| (`codec_q.scaled_qloss`).
- Also a point-loss variant: absolute error of the median, scaled. This matters for TimesFM-2.0, whose quantile
  heads its card calls uncalibrated.
- Δ = loss without − loss with prefix, averaged over runs.
- Dataset score = share of targets with Δ < 0 (sign fixed in advance: higher = seen). Also the median Δ.

**Flat histories.** Targets with own-history std < 1e-6 are excluded from both methods' scores in the primary
analysis (their Δ is trivial). Included as a sensitivity check.

**Static baselines from the same run.**
- Zero-shot loss: the true forecast. TSFMAudit's ℓ0 for Bolt/TiRex comes from a random head, so this baseline is ours
  alone.
- Zero-shot loss relative to seasonal-naive.
- Min-K% over steps.
- 80% interval width.

## 6. Their method, re-run

**Released probes.** `sft_chronos.py`, `sft_tirex.py`, `sft_timesfm.py` and the four references, unmodified, pointed at
our pool in their directory layout (`data/ta_pool/gift`, `data/ta_pool/pretrain`) through their own environment
variables (`GIFTEVAL_ROOT`, `GIFTEVAL_PRETRAIN_ROOT`).
- Deviations, disclosed: TiRex on its torch backend (its CUDA kernels compile at run time and the job image has no
  compiler); VisionTS with a current torch (their recipe pins torch 1.7, which has no Blackwell kernels).
- Separate environments from their pinned versions: TimesFM needs the original `timesfm` ≤ 1.3 on Python 3.11.
- Run on the workspace for evaluation only: not committed, not redistributed.

**Scoring.**
- Their default search (epoch selection per repeat) is primary.
- `--fixed_condition` at epoch 10 is secondary.
- Both All Ref (for MCC, their headline) and All Ref+Det (for AUROC, their best-AUROC variant).

**Out of sample.**
- Their per-split logistic regressions score test datasets they were not fitted on. AUROC uses these test-occurrence
  scores, pooled over repeats exactly as their code does, and is computed on the same test occurrences for our score.
- A cross-fitted τ variant (threshold from out-of-fold calibration scores) is reported, so that their in-sample
  threshold is not what decides the comparison.

**Paper-faithful Bolt probe** (our reimplementation, labelled as such). The spec is frozen now from their §4.1/§B.3:
- the whole backbone is fine-tuned, plus a linear head on the [REG] embedding;
- AdamW, lr 1e-3, weight decay 0.01, gradient clip 1.0, batch 4, 10 epochs, MSE on the context-z-scored target;
- ℓ0 = Bolt's own median forecast, w_t over the backbone only.

It must pass a positive control first: on Q3's Chronos-2 groups, the relative loss drop must be larger on treated
than on control datasets at 16k steps.

## 7. Evaluation

**Per model and label set (L1, L2):**
- AUROC (unit level, bootstrap over units, permutation p);
- on their 30 splits:
  - TPR at FP-0 over unique positive units (Clopper–Pearson) and the realised test FPR;
  - partial AUROC at FPR ≤ 0.05 and ≤ 0.10 (McClish);
  - MCC, Macro-F1 and balanced accuracy computed their way (mean of per-split metrics), with pooled values on a
    second line.

**No 3-model vs 6-model Model-MACRO comparison.**

**Their sign flip.** No sign flip for our score. Their code's flip rule (calibration AUROC < 0.5) is reported
separately.

**Under L2.** Splits regenerated with their `_make_repeated_splits` (uncertain datasets dropped) and their scorer
refitted. "Fitted on L1, evaluated on L2" is secondary.

**Shortcuts (T-D):**
- blind baselines (collection, climate, tier) as rows in every table;
- AUROC within strata: GIFT only (20 datasets); non-climate pretrain;
- a logistic regression of the label on each score + tier.

**Controls.**
- Label swap: model A's score against model B's labels on datasets where the labels disagree.
- Unseen-by-construction datasets (TIME benchmark, phase 2).

## 8. Primary tests (Holm across the three)

- **H1**: mean over Bolt, TiRex and TimesFM-2.0 of [unit-level AUROC(ours, `pre_same_matched`) − unit-level
  AUROC(TSFMAudit All Ref+Det, default)], L2 labels. One-sided, paired bootstrap over units.
- **H2**: the same with `pre_same_shared`, over Bolt and TiRex.
- **H3 (T-C)**: on Q3 (Chronos-2, groups A+B, 16k steps), our standardized difference-in-differences (z against its
  own permutation null) exceeds that of the TSFMAudit probe signal.
  - The probe signal is the No-Ref relative loss drop and efficiency, plus the ScratchCNN reference difference: their
    pipeline cannot be fitted on 7 treated datasets.
  - Joint permutation of treatment over the 3,432 splits.
  - Called "the TSFMAudit probe signal", not "TSFMAudit".

**Power** (statistics review): per-model SE about 0.075; H1 has about 0.7 power for a mean difference of 0.15;
per-model differences are estimates with CIs, not tests.

## 9. Predictions (before running)

- **Bolt**: ours > theirs. Their probe trains only a head.
- **TimesFM-2.0**: unclear. Their probe is real there, and our quantile loss may be weak.
- **Blind baselines**: they explain much of TSFMAudit's L1 AUROC, and less of ours.
- **L1 vs L2**: L2 raises our AUROC on Bolt and TiRex.
- **T-C**: our signal is detectable early (+0.06 at 250 steps on Q3). The probe signal is unknown.

## 10. Jobs

1. Pool (done, workspace, no GPU): `src/ta_pool.py` → `data/ta_pool/` (137 datasets, 6,804 series).
2. `jobs/ta1_ours.sh`: our score, 3 models × 137 datasets × (1 + 5 runs × 5 conditions) inputs (estimate < 1 h).
3. `jobs/ta2_theirs.sh`: their probes + 4 references on the pool, separate environments (a few hours).
4. `jobs/ta3_probe_q3.sh`: TSFMAudit probe signal and the paper-faithful probe on the Q3 checkpoints.
5. Blind baselines and all analysis: CPU, `notebooks/ta_results.ipynb` (reads outputs only).

## 11. Changes from version 0

1. §0 corrected and extended. All Ref selects only the epoch. Family grouping gives 135 units. The runner flags are
   documented (`path_config.py` exists). TiRex ℓ0 is also a random head. Moirai2 runs only through broadcasting. Paper and code differ in features.
   The pool is a "best reconstruction". Flat histories are reported. Blind baselines added.
2. M4 quarterly/yearly are reclassified as uncertain (same source as the seen M4 frequencies). TiRex's
   GiftEvalPretrain labels stay seen: they are documented in its paper's Table 6, not only in a card tag.
3. The single P1–P3 are replaced by H1/H2 (mean over models) with power stated. Units are defined (72).
4. Their method is scored out of fold; a cross-fitted τ is added; their default search is primary; All Ref+Det is used
   for AUROC.
5. Their scorer is refitted under L2; '?' bounds are added.
6. The prefix uses histories only (no concurrent future values). Noise and other-dataset controls are added. Matched
   and shared are co-primary, with the post-Q1 choice disclosed.
7. Point-loss variant; flat-history rule; label-swap control; FP-0 reported as TPR, realised FPR and pAUROC.
8. The paper-faithful Bolt probe is frozen with a positive control. P4 is replaced by H3 with standardized DiDs and a
   joint permutation.
9. Moirai1 is dropped (not a valid comparison); Moirai2 and Kairos move to phase 2.
10. Their authors are to be contacted (released-code differences, labels, run configuration) before anything is
    written up.

## 12. Addendum after TA1 (2026-10-30): diagnostics, exploratory

Added after seeing TA1, so exploratory. The primary result (section 8) stays as it came out.

**What TA1 showed.** On TSFMAudit's pool, our pre-registered score barely separates seen from unseen. Unit-level
AUROC, L1/L2:
- Bolt 0.58/0.57;
- TiRex 0.56/0.50;
- TimesFM-2.0 0.45/0.46.

The blind "tier" baseline reaches about 0.67. On the 20 GIFT-Eval datasets, plain zero-shot loss separates
(0.72–0.83) and our score does not. Several seen datasets have degenerate first windows: electricity/H (start-of-meter
zeros), electricity/W, kdd_cup (interpolated gaps).

**Two diagnostics separate "the method fails" from "the window protocol fails":**
- **D1** (`jobs/ta3_late.sh`): the same series and conditions with each series' last 152 values (variate 0)
  instead of the first 152.
- **D2** (`jobs/ta4_ourbench.sh`): Bolt, TiRex and TimesFM-2.0 on our own benchmark (the 34 datasets and targets of
  Q1, random valid windows, Chronos-family labels for Bolt; matched and native prefixes).

**Reading, fixed now:**
- D1 up and D2 high → the window protocol is the main cause.
- D1 flat and D2 high → the pool's labels or dataset mix.
- D2 low → these models are not fragile in the CoDeC sense.

## 13. Addendum (2026-11-02): running TSFMAudit's released code, and the frozen comparison analysis

Written and committed **before any output of TSFMAudit's method on this pool exists**. Our side (TA1) was already seen
(§12), so nothing about our side changes here. Designed with three agents (run protocol, statistics, framing), then
reviewed (§13.7).

### 13.1 Permission and scope
- Ronald approved running TSFMAudit's released code (github.com/kkevin117/TSFMAudit @ 81d16dfa; no licence file,
  README placeholder "for evaluating and reproducing") for evaluation only, on 2026-11-02.
- Their code and environments stay in `~/tsfmaudit_run` on the workspace, outside this repo: not committed, modified
  or redistributed.
- The CSVs their probes write are our measurements and are kept in `outputs/ta2_theirs`.
- The authors are contacted before any write-up, with the configuration used and the differences found, and a right
  of reply.

### 13.2 Run protocol (probe stage)
- **Probes:** `sft_{chronos,tirex,timesfm,scratch_cnn,scratch_transformer,stat,visionts}.py`, unmodified, no CLI
  arguments.
- **Paths:** set through their own `path_config.py` environment variables (`GIFTEVAL_ROOT`,
  `GIFTEVAL_PRETRAIN_ROOT`, `OUTPUT_DIR`).
- **Jobs:** `jobs/ta2_theirs_a.sh` (Bolt, TiRex, the four references) and `jobs/ta2_theirs_b.sh` (TimesFM-2.0).
- **Environments:**
  - `env_main` (Python 3.12, torch 2.14, chronos-forecasting, tirex-ts 1.3.0 as their recipe pins, numpy 1.26,
    pyarrow 17, scikit-learn 1.5);
  - `env_timesfm` (Python 3.11, timesfm 1.3.0 [torch]);
  - `env_visionts` (Python 3.11, visionts on torch 2.14).

**Deviations, disclosed:**
- pyarrow pinned to 17: their requirements allow any pyarrow ≥ 12, and current pyarrow refuses their numpy < 2 pin.
- TiRex runs on the torch backend. That is also the default in tirex-ts 1.3.0, and their script does not override it.
- VisionTS runs on a current torch instead of their pinned torch 1.7, which has no Blackwell kernels.
- The pool is rebuilt with sorted shards; their loader uses an unsorted glob.
- **Pool rows.** In their directory layout each row is the first 152 values plus a tail: the series' last 152 values,
  or a ramp where those are not finite or constant. Reason: their loader tests NaN and std on the whole row, while the
  probes read only `s[:152]`. With 152-value rows, flat first windows were wrongly dropped; the smoke run kept only 29
  of 50 electricity/H series, which then fell below their evaluator's minimum of 30. Their own `load_dataset_data`
  now returns exactly the pool counts for all 137 datasets (checked 2026-11-02).
- The first probe jobs (568, 569) were cancelled before this fix; none of their output is used.

**Preflight** (`jobs/ta2_preflight.sh`, before the long jobs): for Bolt, TiRex and TimesFM, the wrapper is built as
their `main()` does, then:
- the backbone forward is called outside their try/except;
- their silent fallback paths are counted (TimesFM: a forward hook on the fallback head; Chronos/TiRex: their
  "forward error" prints);
- losses must be finite.

**Not evaluable, fixed now.** A model's released probe is "not evaluable" if any of these holds:
- its fallback path is used on more than 5% of forward calls;
- more than 20% of datasets have a non-finite loss at any epoch;
- the probe's scores take fewer than 3 distinct values across datasets.

A probe that is valid but head-only (Bolt) is not degenerate: it is their released method. If a model is not
evaluable, H1 is the mean over the remaining models, disclosed.

**Fidelity checks**, reported, never used to choose anything:
- `summary.csv` `is_leaked` equals their Table 7 for Chronos, TiRex and TimesFM;
- `num_samples` equals the pool counts;
- grad_norm > 0 and weight_shift increasing for the trained probes;
- their All Ref MCC per model under L1, compared with their Fig. 6 ranges.

### 13.3 Evaluation stage
**Their evaluator,** run from `~/tsfmaudit_run/code` in `env_main` with every default written out:
```
--candidates chronos tirex timesfm --min_samples 30 --n_repeats 30 --random_state 0 --clean_calib_frac 0.8
--leaked_calib_ratio 1.0 --rule S0 --fp_mode fp_k --select_metric mcc --group_split family
```
- One run with the default search (rows `none` = No Ref, `ALL_REFS` = All Ref, `ALL_REFS+DET` = All Ref+Det).
- Three runs with `--fixed_condition {logreg_all, logreg_allrefs_only, logreg_allrefs_plus_det}@e10`, reading only
  the row of the fixed detector.
- Their Table 2 numbers are the MACRO rows: pooled over the 30 splits per model, then averaged over models.

**Out-of-fold scores.** A harness imports their evaluator module unmodified and calls its own `_load_labels`,
`_make_repeated_splits` and `_evaluate_one_setting` once per split. It records every test dataset's score, τ, the
chosen detector and epoch. It must reproduce their evaluator's per-candidate and MACRO numbers exactly before it is
used (tested on synthetic data; repeated on the real outputs).

**Labels.**
- L1: `summary.csv`.
- L2: `*_doc`, with '?' dropped and the splits regenerated by their `_make_repeated_splits` on the remaining datasets.

**Alignment.** Our score is evaluated on the identical splits from the harness's manifest:
- per split, τ = the maximum of our score over the clean calibration datasets, and "seen" = score > τ;
- test datasets where their score was used and ours is finite;
- extra drops are reported.

### 13.4 Estimands and tests (frozen)

**Our scores in the comparison:** the v1 co-primaries, share of targets with Δ < 0 for `pre_same_matched` (all 3
models) and `pre_same_shared` (Bolt, TiRex). The median-Δ variant appears only in rows labelled "chosen after TA1".

**Their variants:**
- All Ref+Det, default search: primary for AUROC.
- All Ref, default search: primary for thresholded metrics (their headline).
- No Ref and the epoch-10 fixed variants: secondary.

**Primary AUROC: unit level** (72 units, §4).
- Their unit scores come from **leave-pair-out cross-fitting**. For every (seen unit, unseen unit) pair, all
  datasets of both units are removed, their full pipeline (standardization, epoch selection, logistic regression) is
  fitted on the rest through their `_evaluate_one_setting` with an injected split, and the two held-out units are
  compared.
- Ours (training-free) is compared directly on the same pairs.
- Why it departs from §6 "pooled test occurrences": under their splits 2 seen datasets per Bolt/TiRex label set never
  reach a test set, and pooled scores mix 30 differently scaled fits.
- Leave-pair-out trains on ~97% of units vs their 80%, which favours them (disclosed).
- The pooled-test-occurrence version is kept as a sensitivity row.

**Secondary:** split-mean AUROC on their 30 splits, for both methods and the blind baseline on the same test sets.
Mean and SD over splits, the mean paired difference, and no p-value (splits overlap). Their MACRO numbers are
reproduced as published.

**Hypotheses (unchanged from §8 apart from H3).**
- H1: D = mean over models [AUROC(ours, `pre_same_matched`) − AUROC(theirs, All Ref+Det)], L2, unit level, one-sided
  (ours > theirs).
- H2: the same with `pre_same_shared`, over Bolt and TiRex.
- Both use a paired bootstrap over units: 5,000 draws from the shared unit universe, one draw used by every model, and
  a draw redrawn if a model has fewer than 3 positives.
- Two-sided 95% CIs are reported next to every difference.
- **H3** (randomized checkpoints) belongs to option 2 and is **postponed**.
- Holm correction over {H1, H2}.

**Second family, registrable now because their side is unseen** (Holm within the family):
- **H4 (shortcut):** mean over models [AUROC(theirs, All Ref+Det) − AUROC(blind tier)], L1, two-sided.
- **H5:** tier-stratified AUROC (pairs only within the same tier, weighted by pairs), against 0.5, for each method.

**Equivalence.** TOST on the 3-model mean with margin 0.20 (the gap between chance and their reported 0.70). A
margin of 0.10 cannot be reached with this sample (90% CI half-width about 0.13). Expected outcome: inconclusive.

**Nulls are phrased as** "the 95% CI [a, b] excludes advantages larger than b for either method", never as
"comparable" or "equivalent".

**Power** (statistics design): per model, only differences of about 0.30 are detectable at 80%; for the 3-model mean,
about 0.22–0.25 under Holm. Per-model results are estimates with CIs.

**Thresholded (FP-0), on their splits, their rule** (τ = max clean calibration score, "seen" = score > τ), for every
method:
- TPR over unique positive units (a unit counts as flagged if flagged in at least half of its test appearances), with
  Clopper–Pearson interval, plus the mean hit rate;
- realised FPR (occurrences; unique clean units with Clopper–Pearson);
- MCC, Macro-F1 and balanced accuracy, as split means and as MACRO pooled values, plus the number of splits with no
  dataset flagged;
- a cross-fitted τ for their method (their calibration scores are in-sample);
- a tie-broken row for ours and the blind baseline, labelled as such: ours by −median Δ, blind by jitter;
- McNemar on unique positive units, descriptive.

**Labels.** L2 is primary; L1 is the arena and the reproduction set. Their scorer is refitted and the splits
regenerated under L2. '?' runs as two scenarios (all seen, all unseen), each refitted. TimesFM under L2 (test sets
about 91% positive) is reported with AUROC only.

**Shortcuts.** In every table:
- blind tier and collection rows;
- within-stratum AUROC (GIFT only; non-climate pretrain), descriptive;
- label ~ tier + rank(score) with a likelihood-ratio test.

**Cost:** GPU-seconds per dataset for each method.

### 13.5 Pre-registered reading of outcomes
- **Theirs clearly better (H1 CI < 0):** say so plainly. Then the question is H4/H5: does it beat the description of
  the dataset? If it does, concede that it sees something on this pool that we do not.
- **Tie, both near the blind baseline:** "neither method exceeds a description of the dataset; this benchmark cannot
  rank detectors"; the comparison is inconclusive.
- **Ours better:** never "we beat TSFMAudit". Note that ours is not significant on its own and that the Bolt release is
  head-only. Their method's paper-faithful reimplementation is option 2 (later).
- **Not evaluable:** report it as such, with the log; ask the authors.

### 13.6 Alternatives kept for later discussion (not run now)
- Option 2: a paper-faithful reimplementation of their probe on the randomized Q3/E4 checkpoints (H3).
- Source-level relabelling of the pool (seen source / cousin / unrelated), with a written criterion applied blind to
  the scores, and a trend test.
- A label-swap control (Chronos vs TimesFM labels where they disagree).
- A TIME-benchmark negative control.
- Moirai2 as a positive control (it used the GIFT-Eval train split).
- Weaker, mixed exposure in Q3.
- A downstream-inflation axis.
- Contacting the authors (to do in any case).

### 13.7 Reviews of this addendum, and the changes (2026-11-02, still before any output of their method)

Two reviews: a "TSFMAudit author" review and a methodologist review. Where this section and §13.1–13.5 differ, this
section governs.

**What the preflight and the smoke run showed (disclosed).** On 2 and 4 datasets:
- The Chronos-Bolt wrapper has 18,456 trainable parameters, exactly the new head. The released Bolt probe is
  head-only, confirmed by running it.
- TiRex: 35.3M trainable parameters (whole model).
- TimesFM: the fallback head was never called, and its zero-shot loss on m4_hourly was 0.07.
- On electricity/H's degenerate first window, TimesFM's training loss diverged (10,890 → 10⁷), and VisionTS's and
  Stat's losses were ≈ 0.
- No comparison number was computed.

**Changes to the run** (author review):
1. **Instrumented runner** (`src/ta2_runner.py`, our code, theirs unmodified). It imports each probe, attaches
   counters, then calls their `main()`. Per dataset: forward calls; fallback calls (TimesFM: a hook on the fallback
   head; Chronos/TiRex: their "forward error" prints); windows scored vs windows present in every evaluation (their
   silent drops); ETS fits that raised (Stat's naive fallback).
2. **Manifest:** package versions of all three environments, the VisionTS checkpoint SHA-256, no `external/tirex` and
   `TIREX_REPO` unset.
3. **Not-evaluable rule, made precise.** Measured on the full-run counters and CSVs, archived. Applied to the 3
   candidates and the 4 references. A probe is not evaluable if any of these holds:
   - fallback calls exceed 5% of forward calls;
   - more than 20% of datasets have a non-finite loss at any epoch, or fewer than 90% of windows scored in any
     evaluation;
   - its All-Ref-input features (loss, drop, displacement) take fewer than 3 distinct values across datasets;
   - Stat: more than 50% of ETS fits fall back.

   If a reference is not evaluable, All Ref and All Ref+Det are reported as not evaluable for that run; they are
   **never replaced by No Ref**. Datasets dropped by their finite-feature mask are listed. If a harness self-check
   fails, nothing from that harness is reported until it is fixed.
4. **Secondary replicate:** Bolt and TiRex with every seed shifted by +1 (random head and data order;
   `jobs/ta2_seedrep.sh`).

**Changes to the analysis:**
5. **Units:** 70 units, not 72. No unit has mixed labels or is partly '?' under L1 or L2.
6. **H1 and H2 are two-sided** (Holm over {H1, H2}), because our side is known to be near 0.5. The v1 one-sided p is
   reported alongside.
   - Bootstrap: 5,000 unstratified joint draws of units from the shared 70-unit universe, one draw used by every
     model; a draw is redrawn if a model has fewer than 3 positives or 3 negatives.
   - p is the percentile-bootstrap two-sided p.
7. **H5 applies to their method only;** ours is descriptive (it is already known). H4 is on L1 because that is their
   published arena; H4 on L2 is reported descriptively.
8. **Leave-pair-out with their calibration rule.** When a pair's training set has more positive than clean datasets,
   positive units are subsampled to 1:1 (20 draws, seeds 0–19, averaged pair outcome). This is primary where the cap
   binds; the uncapped version is sensitivity. Pairs dropped by their code (single-class training set, fewer than 2
   finite test rows) are counted with the reason. '?' datasets are excluded from both pairs and training.
9. **Sensitivity rows:**
   - leave-cluster-pair-out (the fixed source clusters in `metadata/tsfmaudit_clusters.csv`: 48 clusters from 70 units,
     e.g. M4 all frequencies, Caltrans PeMS, NYC TLC, London smart meters), plus a cluster bootstrap, for both methods;
   - holding out only the pair's family units (their grouping);
   - unweighted dataset-level AUROC.
10. **Negative control for their cross-fitted AUROC:** a refit label-permutation null (200 permutations, 150 random
    pairs each, seed 0). It must centre near 0.5, and its spread is compared with the conditional bootstrap's.
11. **Rows reported for their method:** All Ref (their headline) and No Ref next to All Ref+Det. Every Bolt result is
    labelled "released code (head-only)".
12. **Secondary H1 over TiRex and TimesFM only** (backbones fine-tuned), outside the Holm family.
13. **Flat histories:** their probes train on them (their loader keeps them). A matched row of ours with flat
    histories included is added to every head-to-head table.
14. **FP-0 details:**
    - all thresholded metrics for all methods computed with their `_safe_*` helpers on identical splits;
    - a unit counts as flagged if flagged in at least half of all its member datasets' test occurrences (ties count
      as flagged); units with no test occurrence are listed;
    - cross-fitted τ: within each split's calibration set, 5-fold cross-fitting grouped by their family units
      (seed 0); τ = the maximum out-of-fold clean score; test scored with the full-calibration fit;
    - blind tie-break: the mean over 100 uniform jitters (seed 0);
    - for each split, whether τ was set by a climate dataset.
15. **Reproduction criterion,** fixed now and reported prominently, changing nothing else. For each of the three
    candidates under L1, the Fig. 6 profile (No Ref and the four single-reference MCCs): "pass" if every point lies
    within the published error bar. Table 2 and Fig. 3 are 6-model MACROs and are not reproducible with 3 models; our
    3-model MACRO is shown next to them, labelled.

**Requests to the authors** (Ronald to send, before or alongside the run): the run configuration behind Tables 2–3,
the original `stat_sft/summary.csv` (ETS is deterministic, so it checks the pool exactly), and the three candidates'
CSVs.

**Not adopted:** "contact us before the run" as a precondition. The run is evaluation-only and reversible, and the
contact happens in parallel; the request above is the substitute.

**Nice-to-have, scheduled:** a same-seed rerun of 10 datasets per candidate (GPU nondeterminism).

**Implementation notes (harness `src/ta2_harness.py`, built and self-checked on synthetic data before any real output).**

Self-checks:
- (a) The harness reproduces their evaluator CLI with 0 differences in 156 numbers per label set (L1, L2).
- (b) An independent manual refit matches 8/8 leave-pair-out pairs.
- (c) The permutation null centres near 0.5, and the leave-pair-out AUROC is 1.00 on a strong-signal set.

Resolutions of details:
- **Cap:** positive units are added in shuffled order until they reach the clean count. That is their own calibration
  rule (it can overshoot by one unit).
- **Family-only holdout:** fitted per family sub-pair, then averaged.
- **Cross-fitted τ:** keeps each split's chosen detector and epoch.
- **Permutation null:** run for the primary variant (All Ref+Det) only. For No Ref it would cost about 90 CPU hours
  per model.
