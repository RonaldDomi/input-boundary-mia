# Prefix-based membership inference: ReCaLL, Con-ReCall, a classical reference and surrogates (plan, PM1)

Fixed 2026-11-05, before any score of the conditions below exists. Background: `prefix-competitors.html`
(literature and first plan), `project-overview.html` (state of the project, the fresh-data false alarms).
The design came from three agents (code/cost scan, method design from the papers, adversarial critique) and was then
merged here. Rules as in earlier plans: every condition is reported, nothing is chosen after seeing the separation,
and any change is written down with its reason.

Framing: membership inference (MIA) for time-series foundation models. The question here is not "which method wins":
with about 35 datasets per model and CIs of about ±0.15, small AUC gaps cannot be detected. The questions are:
1. Is our share score more than ReCaLL (the published context-perturbation MIA), done faithfully?
2. Does a within-target contrast (Con-ReCall) or a difficulty reference remove the predictability confound behind the
   false alarms on new sources?
3. Does prefix fragility carry exposure information beyond how regular a series is (IAAFT surrogates)?

## 1. Scores (per target x; L0 = loss without prefix, LP = loss with prefix P; ε = 1e-4 in scaled-loss units)

Loss = scaled quantile loss over levels 0.1–0.9 (`qloss9`, mean over future steps), or for Chronos-T5 the mean
negative log-prob per future token. All scores are oriented so that higher = more member-like.

| Method | Per-target score | Dataset score (primary) | Origin |
|---|---|---|---|
| Share score (ours) | sign of mean over 5 runs of (LP − L0), P = same-dataset prefix redrawn per target | share of targets with mean LP > L0 | CoDeC's aggregation, our prefix |
| ReCaLL-TS | mean over K = 5 fixed prefixes of log(LP_k + ε) − log(L0 + ε), P_k = fixed real non-member prefix | median over targets | ReCaLL Eq. 2 (LL(x\|P)/LL(x)), ensemble §5.2 |
| Con-ReCall-TS | mean over k of (LNM_k − γ·LM_k)/(L0 + ε), γ = 1 | median over targets | Con-ReCall §3 |
| Classical ratio | −[log(L0 + ε) − log(L_SN + ε)], L_SN = seasonal-naive loss on the same window | median over targets | TSFMAudit's "LiRA Ratio (Stat)" idea |
| Loss | −L0 | mean | static baseline |
| Min-K% | −mean of the worst 20% of steps of L0 | mean | static baseline |

Secondary scores, reported but never primary:
- ReCaLL with the synthetic prefix (`fix_syn`);
- ReCaLL single prefixes k = 0..4 (as in ReCaLL Table 4);
- share(r > 0) for each fixed prefix;
- the ε values 1e-3 and 1e-2;
- Con-ReCall in log form, log(LNM + ε) − log(LM + ε);
- Con-ReCall with γ = 0.5;
- the classical ratio with AutoETS instead of seasonal naive, if it installs cleanly.

Any γ sweep is post hoc and labelled so.

Moirai: exact NLL can be negative, so differences replace ratios: NLL_P − NLL_0, the Con-ReCall form
(NLL_NM − NLL_0) − γ(NLL_M − NLL_0). The quantile-loss versions are computed as for every other model.

Change before any score (2026-11-05, smoke test only): ε was 1e-3 in the first draft. The local smoke run showed
no-prefix losses of 0.004–0.03 on regular M4-hourly windows, so 1e-3 would compress the log-ratio on exactly the easy,
regular series where the predictability confound sits. The primary is therefore 1e-4, with 1e-3 and 1e-2 as
sensitivity.

## 2. Prefixes (all 384 values = 3 shots × 128, the context budget of the share score)

Every prefix piece is affinely mapped to the target's own-history mean and std ("matched"), as in `pre_same_matched`.
The fixed prefixes are the same for every target and every dataset (ReCaLL's design). Run k = fixed prefix k
(K = 5), so the 5 runs that the share score uses for redrawn prefixes are 5 ensemble members here.

- **`fix_nm`, real non-member (ReCaLL primary): USGS stream discharge, hourly, 2026.** This is a source in no
  documented corpus, with values after every model's release. It is used **only** as prefix material and never
  evaluated, so the false-alarm testbed keeps all 3 of its datasets. Prefix k = 3 windows of 128 values from 3
  different gauges (series order and window positions seeded by (20261105, k, shot), never by the target).
- **`fix_mem`, member (Con-ReCall): London smart meters.** This is documented as seen by every real-data model we
  score (Chronos-T5, Chronos-2, TiRex 1.0, TimesFM-2.0/2.5, Moirai-1.0; TiRex-1.1 inferred). Windows come from the
  first half of each series (inside the trained part). **London smart meters is dropped from evaluation for every
  model and method.** For Chronos-2-Synth and Toto-2.0-base it is not a member: Con-ReCall is "not applicable" there
  and is reported only as a control, where it is expected ≈ 0. For the E4/Q3 checkpoints, London is a member of the
  base model's pretraining, so the randomized member sets stay intact.
- **`fix_syn`, synthetic (ReCaLL secondary).** Per shot: a stationary AR(2) process plus a sinusoid (period drawn
  from {4, 7, 12, 24}) plus a linear trend, seeded by (7777, k, shot). It is deliberately **not** KernelSynth:
  Chronos and Chronos-2 trained on KernelSynth, which would make that a member-distribution prefix for them.
  Caveat: TimesFM trained on ARMA-style synthetic data.
- **`pre_same_matched`** (share score): unchanged. 384 values from other targets of the same dataset, redrawn per
  target and run. For Chronos-T5 the share condition stays as in E2/E4 (`same`, raw pieces, shared binning); its fixed
  prefixes are matched, then binned with the shared scale.

Change before launch (2026-11-05): the USGS legacy data service (nwis/iv) answered HTTP 503 for every gauge, from
the workspace and from the Mac (USGS is retiring that API). The prefix pool is therefore the 5 Alabama gauges fetched on
2026-11-03 (`fetch_data.py usgs_discharge_2026 --limit 5`, identical file on Mac and workspace, MD5 5c8ed1fd…). Each
prefix still uses 3 different gauges; prefixes differ by gauge combination and window. That is 5 gauges, 15 windows of
real non-member data (ReCaLL used about 12 non-member samples).

The prefixes actually used are written to `<out>/prefixes.parquet` (source, k, shot, series, start, values).

## 3. Surrogate datasets (the predictability test)

For every evaluated dataset d there is also "d@iaaft". Every target window (128 history + future, jointly) is replaced
by an IAAFT surrogate: same value distribution, approximately the same power spectrum, new values. Seed:
(crc32(d), target seed, target index); 100 iterations; missing history values are interpolated for the surrogate and
put back as missing. Every condition runs on the surrogates as on the originals (the same-dataset prefix then comes
from other surrogate windows). A surrogate keeps the linear predictability of the data but is not a training
example.

Checked before any score (30 targets each, seed 3):
- At lag 0 the surrogate is a new series: median correlation with the original is −0.14 to +0.14 on M4 hourly/monthly,
  traffic, NN5, tourism, COVID, M5 and FRED-MD.
- For strongly periodic windows the surrogate is close to a time-shifted copy of the original: the median best-shift
  correlation is 0.96 on M4 hourly, 0.31–0.89 elsewhere. Keeping the spectrum keeps a pure seasonal profile.
- So on very periodic datasets the surrogate cannot remove a memorized seasonal profile, and the test is
  conservative there: a "regularity" verdict on them is weaker evidence than on irregular datasets.
- IAAFT assumes stationarity, so trending windows (e.g. cumulative COVID deaths) get wrap-around artefacts.
- The best-shift correlation per dataset is reported next to Δ.

## 4. Models, datasets, seeds (jobs)

| Job | Script | Models | Datasets | Target seeds |
|---|---|---|---|---|
| `pm1_main` | measure_q | Chronos-2, Chronos-2-Synth, TimesFM-2.5, Toto-2.0-2.5B (base), TimesFM-2.0 | 48 + 48 surrogates | 3, 4 |
| `pm1_tirex` | measure_q | TiRex 1.0, TiRex-1.1-gifteval | 48 + 48 surrogates | 3, 4 |
| `pm1_t5` | measure_ts | Chronos-T5-large | 48 + 48 surrogates | 3, 4 |
| `pm1_q3` | measure_q | Chronos-2, Q3 group A and B at step 16,000 | Q3's 19 datasets | 0, 3 |
| `pm1_e4` | measure_ts | Chronos-T5-small, E4 group A and B at step 16,000 | E4's 18 datasets | 0, 3 |
| `pm1_moirai` | measure_q (envs/uni2ts) | Moirai-1.0-R-base | 48 + 48 surrogates | 3, 4 |

- 48 datasets = the 34 of the catalogue plus the 15 TW6 datasets, minus London smart meters.
- Target seeds 3 and 4 are new: no score of any method exists on these targets. Seed 0 on E4/Q3 repeats the original
  scoring targets, so the share score's known effect can be checked. Seed 3 is new there.
- 100 targets per dataset, 5 runs, conditions `pre_same_matched`, `fix_nm`, `fix_mem`, `fix_syn` (Chronos-T5:
  `same`, `fix_nm`, `fix_mem`, `fix_syn`).
- Only the top dose (16,000 steps), plus the base model.
- Excluded, with reasons:
  - other Chronos-T5 sizes, Chronos-2-small and Bolt (redundant; Bolt's labels are inferred);
  - TiRex-2, Moirai-1.1 and Toto-FT (inferred labels, or null twin/T3 results);
  - two more Moirai sizes (same result as base in TW3).
- Labels: `metadata/model_labels.csv`, documented cells only for primary tests (as in the inference-validation plan).

## 5. Classical reference (CPU, after the jobs)

- Seasonal naive with empirical quantiles on exactly the same windows (rebuilt from `targets/*.parquet`; surrogates
  rebuilt with the same function).
- Point forecast ŷ(t+h) = y(t+h−k·m), with k = ⌈h/m⌉. Quantile q = ŷ + Q_q(e_k), where e_k are the k·m-step seasonal
  differences inside the 128-value history.
- Season m per frequency (steps): 5min 12, 10min 6, 15min 96, 30min 48, hourly 24, daily 7, weekly 1, monthly 12,
  quarterly 4, yearly 1. If the history leaves fewer than 32 residuals for the longest horizon
  (128 − ⌈64/m⌉·m < 32), m = 1 (plain naive with h-step errors). Refined 2026-11-05 before any score: the first
  draft's rule ("k·m ≤ 64") would have forced hourly data down to a 4-step "season".
- Loss = the same scaled quantile loss (levels 0.1–0.9, the same scale s).
- Chronos-T5 has no quantile output, so the classical ratio is not applicable for it. Moirai uses its quantiles.

## 6. Hypotheses and tests

Two primary families, Holm within each family. Everything else is descriptive, with source-cluster bootstrap CIs,
shown in one multiverse table, and no p-value is picked afterwards.

**F1, detection on randomized exposure (E4 + Q3; the cleanest ground truth).** For each method:
- D(d) = score(checkpoint trained on d's group) − score(checkpoint of the other group), per dataset d of the 14 group
  datasets, averaged over target seeds 0 and 3;
- statistic: mean D;
- test: exact permutation of the group assignment, stratified by experiment (E4, Q3).
- 6 tests: share score, ReCaLL-TS, Con-ReCall-TS, classical ratio (Q3 only; Chronos-T5 has no quantiles), loss,
  Min-K%.
- Prediction: share score > 0 (replicates E4/Q3). Loss > 0. ReCaLL-TS > 0. Con-ReCall-TS ≈ 0: by E2/E4/Q-B, the
  identity of the prefix does not matter (help term ≈ 0.5), so the member–non-member contrast is expected to be a
  null. Classical ratio = loss here, since the reference is the same for both checkpoints.

**F2, predictability confound (surrogates).** For each prefix method and loss:
- Δ(m, d) = score(m, d) − score(m, d@iaaft);
- H_surr: Δ is larger on documented-seen than on documented-unseen datasets;
- statistic: AUC of Δ (seen vs unseen), pooled over the primary models (Chronos-T5-large, Chronos-2, TiRex 1.0,
  TimesFM-2.5) by a stratified permutation of labels within model, plus per-model AUC;
- 4 tests: share score, ReCaLL-TS, Con-ReCall-TS, loss.
- Reading:
  - surrogates score like the originals and Δ does not separate → the signal is regularity, not exposure;
  - Δ separates → prefix fragility carries exposure information beyond regularity.

**Descriptive / secondary:**
- per-model documented AUCs of every method on the 48 datasets (ReCaLL-TS is descriptive here, because its log-ratio
  was looked at on the old targets);
- false alarms on the 3 fresh new sources (quitobench_hourly, sg_carpark, energinet_2026), with the rule: score ≥
  the median score of that model's documented-seen datasets, same rule for every method;
- twins: TiRex 1.0 − 1.1 (A-only vs other, as in TW1) and Chronos-2 − Synth (seen vs unseen), for every method;
- the 2×2 decomposition of share vs ReCaLL (prefix redrawn vs fixed × share vs median log-ratio);
- the predictability-adjusted residual: score ~ log L0 + width80 fitted on non-members (unseen + fresh) only, then
  seen vs unseen on the residuals;
- the two-way fixed-effects crossover (score = dataset + model + β·seen) over the models with documented labels.

## 7. Analysis rules

- Dataset scores average the two target seeds. Datasets with fewer than 20 targets are dropped (reported).
- Targets with a flat history (own_std ≤ 1e-5) are dropped for every method.
- AUC: seen vs unseen at dataset level. Cousins, ambiguous and inferred labels are left out of primary tests (as in
  TW).
- The analysis code reads `outputs/` only: `src/pm1_analysis.py` (written after the jobs, following this plan).

## 8. Not in this round (next steps)

- At least 12 more brand-new sources, stratified by frequency and domain, list frozen first (fetching, not GPU).
- Prefix-length dose response (96 / 384 / 768) on 3 models.
- The placebo twin (two Chronos-T5 sizes) from saved outputs.

## 9. Changes during the run

- 2026-11-05, job 590 (`pm1_main`) failed in TimesFM-2.5 on favorita_sales, target seed 4, target 2: that target's
  history has no observed value, and timesfm's own NaN interpolation crashes on it. `codec_q.TimesFMScorer` now feeds
  a single 0 for a context with no observed value. The target is dropped in every analysis anyway (flat-history rule,
  §7), so no score changes. The job was resumed (resumable: the finished files were kept).
