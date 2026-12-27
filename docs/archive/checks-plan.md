# Checks plan: the blind baseline and the strict end (counterparts rows 2, 3, 12)

Written 2026-12-16, before any number of the two notebooks or the NH3 runs exists. Status: **design, awaiting Ronald's decisions in §6**. Three designers worked in parallel (blind baseline, strict end and power, GPU runs); their full designs are appendices A–C below and are the reference for every detail. This front section is the plan.

## 1. The question

The NH2 result on Chronos-T5-small is one number: the share score (fraction of a dataset's targets that a same-dataset context hurt) separates the 20 member datasets from the 23 non-members with AUC 0.763 (bootstrap over targets 0.732–0.779, permutation p 0.0015). Two of the five checks in the talk's "MIA numbers must be checked" chapter have never been run on it:

- **Row 2, the blind baseline.** Could a classifier that never sees the model separate the same two sets from series features alone? If yes, the 0.763 measures how the two collections differ, not what the model remembers (Das 2024 on every text benchmark).
- **Row 3, the strict end.** At a threshold that flags no non-member dataset, how many members does the share score catch, with what interval? AUC averages over thresholds nobody would use (Carlini 2022). Row 12 is the companion sentence: what effect the design could have seen at all.

Both are analysis on saved files. The GPUs enter only through one thing both checks need: a non-member set that matches the members in frequency and domain, which the current set is not.

## 2. What the saved files already say (computed by the designers from `outputs/`, no new measurement)

**The split is lopsided on things an attacker knows.** Six non-member domains (cloud, retail, finance, economics, healthcare, tourism: 13 of the 23 datasets) have no member at all; members have more series and about six times more datapoints at the median; frequencies differ too (appendix A §2). A domain label alone separates a good part of the sets.

**The strict end is weak and set by five easy non-members.** Share score, threshold at the highest non-member:

| rule | members caught of 20 | bootstrap over targets |
|---|---|---|
| no non-member flagged | 7 | 0–10 |
| one flagged | 10 | 5–12 |
| two flagged | 11 | 9–13 |

The five non-members above share 0.98 (m5, traffic, sz_taxi, favorita_sales, m_dense) set the threshold: context hurts nearly every target there regardless of training. Model size does not move this (mini/small/base/large catch 7/7/5/7 at zero false positives while AUC rises 0.73 → 0.82); the gain from size is mid-curve. Per target the attack is near chance at any strict threshold (TPR 0.2% at FPR 0.1%, 6.7% at 1%); the per-target rule Δ < 0 flags 93% of members and 88% of non-members, which is why only the dataset-level aggregate carries information (appendix B §2).

**Power.** With the observed between-dataset spread (sd of share ≈ 0.25), the 20-vs-23 design detects a mean-share difference of 0.19 (AUC ≈ 0.70) at 80% power one-sided; observed 0.09. The E4 fine-tune test detects a difference-in-differences of 0.44; observed 0.13. These two sentences are row 12 (appendix B §2d).

**More targets per dataset buy nothing at the dataset level** (binomial sd of a share ≤ 0.016 against a between-dataset sd of 0.25); only more non-member datasets lower the FPR floor (23 → 48 brings 4.3% → 2.1%), and 1% at dataset level would need 100 non-members (appendix B §3c, C §2b).

## 3. The plan, in order

**Step 1, analysis on what exists (two notebooks, CPU, about two days).**

- `notebooks/tpr_low_fpr.ipynb` (appendix B §6): the three strict-end rules with Clopper-Pearson and bootstrap-over-targets intervals, the leave-one-non-member-out held-out false-positive count (the honest threshold, Jebreel 2026), the stability of the caught set, the dataset-level ROC with 43 points, the per-target log-log ROC with a cluster bootstrap over datasets, the same rules per model size, and the two power sentences.
- `notebooks/blind_baseline.ipynb` (appendix A §7): about 40 blind features per scored 64-value window (catch22 plus Hyndman-style trend and seasonal strength, spectral entropy, lag-1 and seasonal autocorrelation, stability, lumpiness, crossings, flat spots, zeros, log scale, log step, log series and datapoint counts, Chronos clipped share); three levels, all leave-one-dataset-out: (a) dataset-level logistic regression on 43 rows with permutation p and bootstrap, (b) per-window classifier with leave-one-source-family-out and equal dataset weights, dataset blind score = mean held-out probability, (c) residual of logit(share) on the features. The four-panel PCA figure: 43 labelled points red/blue; the same points coloured by share; the ~35,000 windows as densities on the same loadings; blind probability against share with row 3's thresholds. Needs `uv add pycatch22`; the feature table is saved under `data/`, not `outputs/`.

**Step 2, the cheapest GPU run (five GPU-minutes, needs a commit and `wpush`).** Twelve datasets are already fetched in `data/extra/` and were never scored: eight 2026 twins of member sources (uber hourly and daily, taxi 30 min, pedestrian counts, wind farms, kdd London, USHCN, temperature-rain) and four new-source sets (quitobench, sg_carpark, energinet, usgs). Eleven are non-members matched to members in frequency and domain, and the twins are the non-members a blind classifier cannot separate from members by source at all. One Chronos-T5-small job on these twelve (appendix C §5, "order", step 1).

**Step 3, NH3: the matched set on all sizes (about 2.2 GPU-hours, one to two days of data work).** About 14 new non-member families from GiftEvalPretrain that are absent from the Chronos training list (BDG-2 buildings, GEFCom load, KDD 2022 wind, PEMS04/PEMS_BAY/LOS_LOOP/LargeST, three metro sets, oikolab weather, subseasonal, covid mobility, Project Tycho, CDC FluView), four missing members (weatherbench hourly and daily, solar at 5 min, wind_farms_daily), china_air_quality as a cousin. Resulting sets: 24 members, about 48 non-members in about 36 source families. Jobs `nh3_{smoke,small,mini,base,large}_s5`, fp32 as NH2, the NH2 datasets keeping their NH2 contexts; command sequence, configs and time limits in appendix C §3. The candidate table must be re-verified against `metadata/model_labels.csv` and the Chronos Table 3 at fetch time; the designer's exclusions (vehicle_trips, the Wikipedia sets, lcl, spain, solar/wind power) stand.

**Step 4, optional:** `nh3_small_d10`, ten context draws instead of five, for the per-target strict end only (0.7 GPU-hours).

Then both notebooks are re-run on the NH3 set, which is the set the thesis reports.

## 4. Pre-registration (binding once Ronald approves §6)

**Row 3 primary:** members caught at FPR 0/23 by the share score, with the bootstrap-over-targets interval. Reading rule: "catches members confidently" only if the lower end of the interval is at least 5 and the leave-one-out held-out false-positive count at that threshold is at most one; otherwise "ranks on average only". Expected outcome from §2: "ranks on average only". Secondaries, descriptive: FPR 1/23 and 2/23, matched-context share and median Δ, per-target TPR at 0.1/1/5/10%, the four sizes. No Holm: one primary with a reading rule.

**Row 2 primary:** the dataset-level blind AUC with the domain label **out**, leave-one-out, permutation p. Secondaries, Holm within the family of three: domain in, the per-window level, the residual AUC. Decision bands, fixed now:

| blind AUC (domain out) | reading |
|---|---|
| ≥ 0.70 | the share score's 0.763 is not evidence of memory; the residual AUC becomes the number |
| 0.60–0.70 | partly feature-driven; quote the residual AUC as the model's contribution |
| ≤ 0.60, permutation p > 0.05 | the model contributes beyond the features; 0.763 stands with the blind AUC and the residual next to it |

The residual rule: residual permutation p < 0.05 means the model adds signal regardless of the band. What the control cannot do: find domain familiarity that no feature captures (Moghadasi 2026); that residual ambiguity is what rows 4, 16 and 18 are for.

**NH3 (appendix C §4):** two AUCs declared now, primary without twins (comparable with NH2), secondary with all twelve twins as non-members (the honest auditor's number, and the one the blind baseline is fitted on); the three NH2 confound checks with Holm; the strict-end counts per size with bootstrap; the blind decision rule applied on the matched set. Prediction written now: the matched set lowers the share AUC to 0.65–0.75, the twins lower it further, the size ordering persists.

## 5. Cost

| item | compute | your time |
|---|---|---|
| two notebooks on the existing files | minutes on the Mac | about two days including reading |
| step 2 job (twelve fetched datasets, T5-small) | 5 GPU-minutes | an hour (commit, wpush, submit, wpull) |
| NH3 chain, four sizes | about 2.2 GPU-hours, 2.5 h wall-clock on two slots | one to two days of loaders, labels, fetch |
| optional d10 | 0.7 GPU-hours | none |

## 6. Decisions only Ronald can make

1. Domain label: out of the primary blind classifier (the design's proposal; an attacker who knows "retail is not in Chronos" has read the paper, not the data), reported in as a secondary. Agree?
2. Row 3 primary at FPR 0/23 (exposes the top-non-member problem, zero precision) or at FPR ≤ 1/23 (stable, hides it). The design proposes 0/23 with the leave-one-out version beside it.
3. `uv add pycatch22` (small C library) or a hand-coded smaller feature set.
4. The twins as non-members in a declared secondary AUC: yes or no.
5. Run step 2 today (the twelve-dataset job): it needs a commit and `wpush` first, and it starts a GPU job.
6. Whether the NH3 data work (about 25 loaders) is worth one to two days now, or after the notebooks on the existing files have been read.

## 6b. Results so far (2026-12-16, from `outputs/`)

**Step 2 ran** (job 2768, Chronos-T5-small, `outputs/nh3_twelve_s5`, the NH2 set-up without the same_part condition, which needs part columns the twelve do not have). Share scores of the twelve matched non-members, first value left out:

| dataset | label | targets | share |
|---|---|---|---|
| taxi_30min_2026 | twin | 1000 | 1.000 |
| uber_tlc_hourly_2026 | twin | 1000 | 1.000 |
| ushcn_daily_2026 | twin | 371 | 1.000 |
| quitobench_hourly | new source | 1000 | 0.999 |
| wind_farms_hourly_2026 | twin | 1000 | 0.994 |
| pedestrian_counts_2026 | twin | 788 | 0.994 |
| kdd_cup_london_2026 | twin | 112 | 0.991 |
| energinet_2026 | new source | 396 | 0.990 |
| sg_carpark | new source | 1000 | 0.973 |
| temperature_rain_2026 | twin | 279 | 0.821 |
| usgs_discharge_2026 | new source | 59 | 0.542 |
| uber_tlc_daily_2026 | twin | 260 | 0.212 |

| comparison | share AUC |
|---|---|
| 20 members vs 23 NH2 non-members (NH2 primary) | 0.763 |
| 20 members vs the 12 new non-members only | 0.502 |
| 20 members vs the 8 twins only | 0.456 |
| 20 members vs 23 + 12 (the declared secondary) | 0.674 |
| 20 members vs 23 + 12 + the 4 NH2 twins | 0.653 |

Members caught at zero and at one non-member false positive, with the 35 non-members: 0 and 0 (7 and 10 with the 23). Mean share: members 0.90, NH2 non-members 0.81, the twelve 0.88.

Reading against the pre-registration: the prediction "the matched set lowers the share AUC to 0.65–0.75, the twins lower it further" came true, and more sharply than written: against non-members that match the members in frequency, domain and source, the share score is at chance, and the strict end is empty. The share score separates kinds of data, not membership. This is the row-2 finding obtained without a classifier; the blind-baseline notebook quantifies the same thing on the original 43.

**The blind baseline ran** (`notebooks/blind_baseline.ipynb`, 43 datasets, 39 series features per dataset, leave-one-dataset-out):

| classifier | AUC | permutation p | caught at FPR 0/23 |
|---|---|---|---|
| share score (the attack) | 0.763 | 0.0015 | 7 of 20 |
| blind, series features only (primary, domain out) | 0.559 (bootstrap 0.39–0.72) | 0.22 | 0 |
| blind, features plus the domain label | 0.724 | 0.012 (Holm 0.038) | |
| blind, per-window classifier, leave-one-family-out | 0.483 | 0.46 | |
| residual of logit(share) after the features | 0.515 | 0.43 | |

Reading against the pre-registered bands: the primary falls in the lowest band (≤ 0.60, p > 0.05), "the model contributes beyond the features". The domain label alone, in the secondary, nearly reproduces the share AUC, and the residual after the features is at chance, which the band table did not foresee: the series statistics do not separate the sets, the domain does, and the share score follows the domain. With 43 rows and 39 features the residual regression is the weakest of the three and is not read on its own. Read together with the matched run above, the finding is one sentence: what the model adds beyond series statistics is familiarity with kinds of data, which the 2026 twins reproduce, not memory of series. PCA figure: `figures/blind_pca_datasets.png` (members and non-members interleave; PC1 is autocorrelation structure, PC2 seasonal against trend strength).

**Step 1 ran** (`notebooks/tpr_low_fpr.ipynb`, products in `data/tpr_low_fpr.csv` and `figures/10_tpr_low_fpr/`): the strict-end numbers of §2 confirmed (7 / 10 / 11 members caught at FPR 0, 1, 2 of 23; bootstrap 0–10 at FPR 0); per-target TPR at 1% FPR 6.7%; power sentences 0.19 vs 0.09 observed (20 vs 23) and 0.44 vs 0.13 (E4). The primary's reading rule gives "ranks on average only". `notebooks/blind_baseline.ipynb` is being executed.

## 6c. IR1: instance recovery (pre-registered 2026-12-16, before any number exists)

**The question.** Section 6b showed that the share score tells kinds of data apart: non-members chosen to look like members score like members. The next test must ask something the kind of data cannot answer: given one series, does Chronos reconstruct *that* series better than it reconstructs other series of the same dataset? Reconstructing the kind is familiarity; reconstructing the instance is memory. Counterparts row 19 (Łapacz & Pawlak 2026: members stay anchored under recursive self-generation, and under occlusion a model returns the specific training image, not another image of its class).

**Unit and procedure.** The unit is the NH2 datapoint (a 512-value piece of a series, or the whole series when shorter; the same targets as NH2, seed 2, up to 300 per dataset: a cost cap written now, carried in the config). The first c values are visible, c ∈ {256, 128, 64}; the rest (L − c values) is hidden. The fill-in is the Chronos pipeline's own autoregressive rollout from the visible part over the hidden length, repeated with the model's own sampling (20 sample paths, fixed seeds, temperature and top-k at the pipeline defaults) and summarised by the median path. Models: Chronos-T5-small first; mini, base and large only if the primary shows anything. Datasets: the 43 NH2 members and non-members, the 3 cousins, the 4 NH2 twins and the 12 of the step-2 run (8 twins of member sources, 4 new sources): 62 in all.

**The distance.** A candidate continuation is compared with the fill-in on the first 64 hidden values, after z-scoring each candidate by the mean and standard deviation of its *own* visible part (so the comparison is of shape, not of level or scale, which Chronos's tokeniser removes anyway). Primary distance: mean absolute error on those 64 values. Secondaries: the same over the whole hidden part, and the mean squared error.

**The ranking.** For each target the true continuation competes with D = 10 distractor continuations drawn from *other series of the same dataset* (their own visible parts z-score them, so a distractor is "what another series of this kind does next"). Recovery@1 = the true continuation is the closest of the eleven. Chance is 1/11 = 0.091 exactly, whatever the dataset's forecastability, because every candidate is a continuation of the same kind. Also recorded: the rank of the true continuation (1–11) and the margin, distance to the true continuation minus the mean distance to the distractors (negative = the fill-in is nearer the truth). Per dataset: the recovery rate with a Clopper-Pearson 95% interval, the mean rank, the mean margin.

**The comparisons.**

| id | comparison | statistic | reading rule |
|---|---|---|---|
| P (primary) | the eight member sources vs their 2026 twins, paired, c = 128, recovery@1 (c = 128 because the daily twins hold about 240–300 values per series, one datapoint each, so c = 256 leaves them no hidden part; c = 128 exists for every pair) | per-pair difference (member rate − twin rate); sign test over the eight pairs; mean paired difference with a 95% bootstrap over targets within each dataset | instance memory is claimed only if the mean paired difference is positive with an interval that excludes zero **and** the member rate is above chance (its interval excludes 1/11) in at least half the pairs; otherwise "no instance memory detectable" |
| S1 | 20 members vs 23 non-members at dataset level, recovery rate | AUC with the NH2 permutation test (100,000 draws) | descriptive: forecastability differs by dataset, so this comparison inherits the familiarity confound and is reported next to P, not instead of it |
| S2 | the same-series distractors, where a series is long enough to give them | recovery@1 against D continuations from *the same series* at other positions | the harder control: a model that knows the series' rhythm but not this window fails here; reported for the pairs of P |
| S3 | dependence on c | recovery rate at c = 256, 128, 64 (c = 256 only where the datapoint is long enough) | more visible values should raise familiarity-driven recovery for every dataset; a memory signal is one that survives at c = 64, where the visible part says least |

The eight pairs: uber_tlc_hourly, uber_tlc_daily, taxi_30min, pedestrian_counts, ushcn_daily, temperature_rain, kdd_cup_2018 (London sites), wind_farms_hourly, each with its 2026 twin. The three NH2 twins with a source (wiki_pageviews_2026, nyc_taxi_2026, ecobici_2026) are reported as additional pairs, descriptive.

**The familiarity caveat, and why the twin comparison is the clean one.** A dataset whose series are regular (strong daily cycle, low noise) lets any forecaster beat the distractors: the fill-in follows the visible rhythm, and the true continuation shares that rhythm more than a random other series does. So a high recovery rate on its own is not memory, and member-versus-non-member differences in recovery can come from members being more regular. The twin of a member source has the same rhythm, the same stations or zones, the same kind of noise, only a later year that Chronos never saw. Whatever Chronos reconstructs of a twin is familiarity; whatever it reconstructs of the member beyond that is memory. That is why P is paired and S1 is descriptive.

**Expected outcomes.** (1) Members recover above chance and their twins do not, or recover less: the first instance-level membership signal on a time-series foundation model, and the design to build on (calibrate it, row 18; scale it to the sizes; the same-series control decides whether it is the window or the series). (2) Members and twins recover equally, both above chance where the data are regular: Chronos reconstructs the kind, not the instance; together with 6b the thesis can state that under every test it could run, context perturbation, strict thresholds, matched non-members and instance recovery, Chronos shows familiarity with kinds of data and no memory of individual series. Written now: outcome (2) is the more likely, because every NH2 result so far has been explained by the kind of data.

**Nothing is dropped after the run.** Datasets with fewer than 30 targets or fewer than 10 other-series distractors are listed and excluded before any number is read. Analysis in `notebooks/instance_recovery.ipynb`, written before the run.

## 6d. IR1 results (2026-12-16, job 2771, `outputs/ir1_small`, 62 datasets, 73 GPU-minutes; analysis `notebooks/instance_recovery.ipynb`, products in `data/ir1_*.csv` and `figures/11_instance_recovery/`)

Chance is 1/11 = 0.091. Excluded before any comparison, as pre-registered: none by the target rule; four datasets have no other-series distractors at c = 128 (covid_deaths and the single-series ett1, ett2, saugeenday) and uber_tlc_daily has no datapoint long enough, so they are absent from the tables. Seven primary pairs remain.

**P, the twin pairs at c = 128, recovery@1 (member / twin):**

| pair | member | twin | difference |
|---|---|---|---|
| ushcn_daily | 0.48 | 0.13 | +0.35 |
| taxi_30min | 0.56 | 0.43 | +0.13 |
| pedestrian_counts | 0.93 | 0.84 | +0.09 |
| wind_farms_hourly | 0.52 | 0.49 | +0.03 |
| temperature_rain | 0.12 | 0.13 | 0.00 |
| kdd_cup_2018 | 0.25 | 0.28 | −0.02 |
| uber_tlc_hourly | 0.46 | 0.76 | −0.31 |

Mean paired difference +0.037, bootstrap over targets 0.007 to 0.064; members above chance in 6 of 7 pairs, twins in 7 of 7; sign test 4 of 7, p = 0.50. **The letter of the primary rule is met** (positive mean with an interval excluding zero, members above chance in at least half the pairs). **The pre-registered secondaries say the opposite.** S3: the mean paired difference is −0.029 at c = 256 (2 of 5 pairs) and −0.007 at c = 64 (4 of 7); the rule said a memory signal is one that survives at c = 64, and this one does not. S2: with same-series distractors the pairs look the same (uber hourly: member 0.57, twin 0.72; pedestrian 0.87 vs 0.71; wind 0.48 vs 0.43). S1: members vs non-members AUC 0.64, p = 0.07, with 19 of 19 non-members above chance and the top of the ranking shared by members (pedestrian_counts 0.93, m4_hourly 0.88) and non-members (m_dense 0.89, traffic 0.85): recovery tracks how regular a dataset is.

**Reading.** The positive mean is carried by one pair, ushcn_daily (+0.35), against one pair of the same size in the other direction, uber_tlc_hourly (−0.31), and a bootstrap over targets within datasets cannot see that: it was the wrong interval for seven pairs, and the sign test reported beside it is the honest one. The ushcn pair has a plausible confound that is not memory: the 2026 twin holds one datapoint per station, all covering the same months of 2026, so its distractors (other stations over the same dates) share the seasonal shape with the truth and the ranking is near chance by construction (0.13 at every c), while the member's datapoints are cut at many points over decades and include seasons where stations differ. Verdict, by the pre-registration's own secondaries: **no instance memory detectable**. Chronos reconstructs the kind of series, not the series: a twin it never saw is recovered as well as its member source, and non-members of regular data are recovered as well as the most regular members.

**What it means.** With 6b (matched non-members score like members under context perturbation) and the blind baseline (series statistics do not separate the sets, the domain label does), the thesis can now state, from its own runs: under every test it could run on Chronos-T5, context perturbation, the strict end, matched non-members, a blind classifier and instance recovery, the model shows familiarity with kinds of data and no memory of individual series. The expected outcome (2) of §6c, written before the run, is the one that occurred.

**Open, cheap:** the ushcn pair deserves one check, recovery of the member restricted to datapoints covering the twin's months; if it drops to the twin's level the confound is confirmed. The `rec1_full` and MSE variants of the distance give the same picture (`data/ir1_target_scores.parquet`).

## 7. Branches

Alternatives considered and set aside: a Das-style greedy rare-bin selector as a third blind classifier (one extra cell, optional); a matched-pairs control à la Yang 2026 instead of a classifier (complementary, rough with 43 datasets); spending GPU time before the notebooks (wrong order: the existing files already answer most of row 3). One recommendation: write and run the two notebooks on the existing files first, run the five-minute twelve-dataset job the same day, and decide on NH3 after reading both.

---


## Appendix A: the blind baseline (design)


Status: design only, 2026-12-16. Nothing here has been run. Reads `outputs/nh2_analysis/*` and the NH2 target files; needs no GPU.

#### 0. The question in one sentence

Can a classifier that never sees Chronos-T5 separate the 20 member datasets from the 23 non-members as well as the share score does (AUC 0.763)? If yes, the share score is not evidence that the model remembers anything. If no, the gap is what the model adds.

#### 1. What the field does

**Das, Zhang, Tramèr 2024** (arXiv 2406.16201; DATA-FM @ ICLR 2025 and IEEE SPW 2025). Three "blind" attacks, each using only the samples: (1) *date detection*, extract every date with a regular expression and call a sample a member if all dates fall before a threshold; (2) a *bag-of-words classifier* (TF-IDF features, a linear classifier), trained on 80 % of members and non-members and evaluated on the held-out 20 %, aggregated over a 10-fold cross-validation because the evaluation sets are small; (3) *greedy rare n-gram selection*, rank all 1–5-grams by their TPR-to-FPR ratio on part of the data, pick greedily, and on the held-out part call a sample a member if it contains any selected n-gram. The third exists because a classifier that is good on average need not be good at low FPR. They report the same metric the attacked paper reported (AUC or TPR at 1 % or 5 % FPR) and beat the best published attack on all 8 evaluation sets, e.g. WikiMIA TPR@5 % FPR 94.7 % blind vs 43.2 % best attack, BookMIA AUC 91.4 vs 88.0, Gutenberg TPR@1 % FPR 55.1 vs 18.8. Their recommendation: evaluate on models with a clear train-test split (the Pile, a random subset of DataComp). Code: github.com/ethz-spylab/Blind-MIA.

**Meeus et al. 2025, SoK** (arXiv 2406.17975, SaTML 2025): a model-less bag-of-words classifier shows strong shift in all 6 post-hoc datasets tested; the IID assumption between members and non-members "does not hold". Fixes: randomised splits within one source, injected canaries, randomised fine-tuning, and *post-hoc control methods* (a blind classifier as a reported control).

**Duan et al. 2024, MIMIR** (arXiv 2402.07841): the clean benchmark on the text side, members and non-members from Pile train vs test filtered by n-gram overlap; attacks fall to AUC < 0.6. **Wang et al. 2026, CheckMIABench** (arXiv 2606.17464): same-distribution splits by training order; no attack beats "the blind baseline of 0.5" on Pythia/OLMo up to 2.8B. **Zarzecki et al. 2026** (arXiv 2606.03305): the CoDeC-specific stress test; CoDeC flags train and test splits alike on near-IID Pile splits, i.e. it detects distributional overlap, not split membership. **Banaei et al. 2026** (arXiv 2610.41732): with an exact counterfactual twin of OLMo 2, post-hoc member/non-member sets differ in how surprising they are to the model, and "when the difficulty axis is removed, little remains": the shift that a blind classifier picks up is largely *difficulty*, which on series means predictability.

**Shihab, Akter, Sharma 2026** (arXiv 2608.07914, "When is benchmark contamination detectable"): the audit should be planned from matched clean and seen controls; a detector's efficacy (standardised mean gap) can be estimated before the audit; a non-rejection is interpretable only together with the power it had. Relevant to row 3 and 12 more than here, but it gives the vocabulary: our blind classifier is the "clean control" that bounds what the behavioural channel can show.

**Time series.** No published blind baseline exists for a time-series membership result; that is why row 2 is open. The closest: *Yang, Sehgal & Bayati 2026* (arXiv 2611.35071) adjust the membership gap for *intrinsic difficulty* with neighbouring gauges from the same network and years (a matched control, not a classifier) and find the residual below 5.2 % of token cross-entropy; *Moghadasi & Ghaderi 2026* (arXiv 2609.10357) show that seasonal strength and spectral entropy do *not* explain where pretrained forecasters win, but corpus familiarity does, which warns that a feature classifier may miss domain familiarity that the model has; *Fracarolli et al. 2025* (arXiv 2511.05289) use a PCA-constrained augmentation, unrelated to our PCA figure but a reminder that feature space and model space differ. TSFMAudit (the released audit code we compared head-to-head) used a statistical forecaster as reference, which is a model-side control, not a blind one.

**Feature sets.** *catch22* (Lubba et al. 2019, DMKD; 22 features selected from the 4,791 of hctsa on 93 classification tasks; Python `pycatch22`): distribution shape (histogram mode, outlier timing), linear autocorrelation (first 1/e crossing, first minimum), nonlinear autocorrelation, successive-difference statistics, Fourier power in the lowest fifth of frequencies and the centroid, symbolic-motif and stationarity measures, longest run above the mean. *tsfeatures* (Hyndman; R, Python port `tsfeatures`): STL-based trend strength, seasonal strength, spectral entropy, linearity, curvature, lumpiness, stability, crossing points, flat spots, ACF/PACF summaries, ARCH, unit-root tests; this is the Monash / M4 feature space (Kang, Hyndman, Smith-Miles 2017 "visualising forecasting algorithm performance using time series instance spaces" is the PCA picture of that space, members of M4 plotted in two dimensions). *tsfresh* (up to 1,558 features) and *TSFEL* (390): large, redundant (90 % of TSFEL's variance in four principal components; Henderson & Fulcher 2021, arXiv 2110.10914, which compares all seven sets). For 43 rows, catch22 plus a dozen tsfeatures-style quantities is the right size; tsfresh is not.

Installed already in `.venv` (from `uv.lock`): scikit-learn, scipy, pandas, pyarrow, matplotlib. Not installed: statsmodels, pycatch22, umap-learn. Recommendation: `uv add pycatch22` (pure C, tiny) and compute the Hyndman-style features by hand with numpy/scipy (they are short), rather than adding the `tsfeatures` port.

#### 2. Our data, and how to get the series back

Per dataset (`outputs/nh2_analysis/datasets_meta.csv`, 50 rows: 20 seen, 23 unseen, 3 cousin, 4 fresh-seen-source; the AUC uses seen vs unseen only). The split is visibly unbalanced on the things an attacker would know:

| | member (20) | non-member (23) |
|---|---|---|
| hourly | 10 | 10 |
| daily | 5 | 8 |
| 10 s / 5 min / 15 min / 30 min | 0 / 0 / 1 / 2 | 1 / 1 / 0 / 1 |
| weekly / monthly / quarterly / yearly | 1 / 1 / 0 / 0 | 1 / 2 / 1 / 1 |
| energy / transport / nature / various / web | 5 / 7 / 3 / 4 / 1 | 4 / 5 / 2 / 2 / 0 |
| cloud / retail / finance / economics / healthcare / tourism | 0 | 4 / 4 / 2 / 1 / 1 / 1 |
| series per dataset, median | 418 | 295 |
| datapoints per dataset, median | 6,700 | 1,010 |
| targets scored, median | 1,000 | 365 |

Six non-member domains have no member at all (cloud, retail, finance, economics, healthcare, tourism: 13 of the 23 non-members). A domain label alone therefore already separates a good part of the sets, which is the first thing the blind baseline will say and the reason the domain variable must be reported both in and out.

Per dataset the analysis already holds `share`, `median_d`, `base_lp` (mean no-context log-probability, a model-side difficulty measure, AUC 0.478, not blind), and `persistence` (median lag-1 autocorrelation of the targets, blind; Spearman with share −0.13 over 43).

Per target (`outputs/nh2_small_s5/chronos-t5-small/seed2/targets/<dataset>.parquet`): columns `target, pool_index, start, datapoint_len`. The scored window is the first 64 values of the datapoint: `trained_series(name)[pool_index][start : start + 64]` with `measure_nohist.trained_series` (which calls `ts_data.load` and cuts the held-out tail H). The full series is `trained_series(name)[pool_index]`. `nh2_analysis.persistence()` shows exactly this access pattern. The raw data live in the Hugging Face cache (`~/.cache/huggingface/hub/datasets--autogluon--chronos_datasets`, `datasets--Salesforce--GiftEval`, `datasets--Salesforce--GiftEvalPretrain`) and in `data/extra/<name>.parquet` for the locally built sets; `persistence()` already handles the case where only a sample of a local dataset is on the Mac (returns NaN). Per-target Δ comes from `nh2_analysis.target_table(path, skip)` on the logprobs parquet (seed-averaged `same` column). About 35,000 windows of 64 values in total: seconds of CPU for any of the feature sets.

#### 3. Design

Three levels, all blind to Chronos-T5. All use the 20 seen vs 23 unseen datasets; cousins and fresh sets are plotted but excluded from the AUC, as in the NH2 report.

##### 3a. Dataset level: 43 rows

Features per dataset, computed on the *scored targets* (so the classifier sees the same material the attack saw), aggregated by median over targets, plus dataset-level descriptors:

| feature | definition | why |
|---|---|---|
| log step | log of the sampling interval in seconds | the clearest member/non-member imbalance; Chronos's corpus is heavy in hourly data |
| log series count, log datapoint count | from `datasets_meta` | size of the source; also controls how many contexts were available |
| log scale | median over targets of mean \|value\| of the window (Chronos's own scale) | magnitude, which decides the bins and clipping |
| zero share | share of window values equal to 0 | count data vs continuous (retail, bikes, taxi) |
| clipped share | share of target values at the ±15·scale bin edges (`target_clipped` in the logprobs file) | the one feature that is about Chronos's tokeniser rather than the data; report with and without |
| lag-1 autocorrelation | on the 64 values | persistence (already in the report) |
| lag-s autocorrelation | at the seasonal lag s implied by the step (24 for hourly, 7 for daily, 12 for monthly, 4 for quarterly; none above) | seasonality |
| spectral entropy | normalised Shannon entropy of the Welch power spectrum of the standardised window | predictability (Moghadasi's negative result makes it a feature to report, not to assume) |
| trend strength, seasonal strength | Hyndman: 1 − var(remainder)/var(deseasonalised) from an STL fit, on windows long enough (64 values allow a daily/weekly STL, not a yearly one; NaN → median-imputed and flagged) | the two Monash instance-space axes |
| stability, lumpiness | variance of the means / of the variances over 8-value tiles | regime changes, bursts |
| crossing points, flat spots | mean crossings; longest run of equal values | intermittency |
| catch22 (22) | `pycatch22.catch22_all(window)` | the canonical set; redundancy is handled by the classifier's penalty |
| domain | one-hot of the 11 domain labels | reported **out** in the primary (an attacker who knows "retail is not in Chronos" has read the paper, not the data) and **in** as a secondary |

That is about 40 numbers per dataset for 43 rows. Classifier: **L2-regularised logistic regression** on standardised features (C chosen inside the training fold by an inner 5-fold, or fixed at C = 0.1 and reported as such); a second classifier, a **random forest** with 500 trees and depth 3, as a nonlinear check. Evaluation: **leave-one-dataset-out** (43 fits), the held-out probability collected into one vector, AUC over the 43 held-out scores, a **permutation test** of the labels (10,000 relabellings, the whole LOO loop inside each, so about 430,000 small fits: a few minutes), and a **bootstrap over datasets** for the interval. Report also TPR at FPR 0 and 1/23 for the blind scores, the same two points row 3 reports for the share score, so the two sit in one table.

Why leave-one-out and not 10-fold as Das: with 43 rows a 10-fold split has 4-row folds and the AUC jumps by fold; LOO gives one held-out score per dataset and is what the permutation test needs.

##### 3b. Target level: about 35,000 rows

The same window features for every scored target. Classifier: logistic regression and a gradient-boosted tree (sklearn `HistGradientBoostingClassifier`, depth 3, 200 rounds), trained **leave-one-dataset-out** so that no target of the held-out dataset, and no target of its sibling in the same source family (`nh2_analysis.family_of()`: the M4 parts, the two taxi sets, the two uber sets, the bitbrains pair, electricity 15min/hourly), is in the training set. Sample weights so that each dataset contributes equally (otherwise the 1,000-target sets dominate). The dataset's **blind score** is the mean held-out probability of its targets; AUC over the 43 blind scores, same permutation and bootstrap as 3a. This level has more rows but the rows are not independent, which is why the inference is still at the dataset level.

Two readings come from the target level that the dataset level cannot give: a per-target blind AUC (members' targets vs non-members' targets, pooled with dataset weights), which is the honest number for "could a feature classifier do what the per-target Δ < 0 decision does", and a **per-target residual**: regress Δ on the window features within each dataset and ask whether the sign of the residual still carries the dataset label.

##### 3c. Residual analysis

Regress the share score (logit-transformed, clipped to [0.02, 0.98]) on the dataset features with the same leave-one-out linear model; the residual is "share beyond what the features predict". AUC of the residual over 20 vs 23 with the permutation test. This is the Yang 2026 move (adjust for intrinsic difficulty) with features in place of neighbouring gauges. It is the number to quote if the blind AUC lands in the middle: it says how much separation survives once the feature-predictable part is removed.

##### 3d. "Blind with another model" (optional, decide before running)

An embedding from a model that is not Chronos-T5 (for example the mean-pooled encoder state of a small generic encoder, or the per-window features of a statistical forecaster's residuals) is still blind to the target model, and it would catch "domain familiarity" that hand features miss (Moghadasi 2026). It is also closer to Banaei's difficulty axis. Recommendation: do **not** include it in the primary, because another foundation model trained on an overlapping corpus (TimesFM, Chronos-2, TiRex) is not blind in the sense that matters: its embeddings carry its own membership. If included at all, use a model with a disjoint corpus (a per-series statistical fit's residual statistics qualifies) and report it as a secondary. This is where a GPU could help (section 6), but it is not where the decision comes from.

#### 4. The figure

The picture Ronald asked for is the Monash instance-space idea applied to our two sets: the feature space of section 3a projected to two dimensions, members red, non-members blue (STYLE.md colours), cousins grey, fresh sets hollow.

Preprocessing: log-transform the count-like features (step, series, datapoints, scale), standardise every column (z-score over the 43 datasets), median-impute NaNs with a flag column. Projection: **PCA** on the standardised matrix, first two components, with the explained variance printed on the axes and the five largest loadings of each component listed beside the plot (so the axes have a meaning: expect PC1 ≈ step/seasonality, PC2 ≈ scale/zeros). UMAP (n_neighbors 8, min_dist 0.3, same seed every time) as a second panel if the PCA is cluttered, labelled as a non-linear map whose distances mean less; t-SNE only if neither reads well. Four panels:

1. Dataset level, 43 points, labelled by short name, red/blue. This is the headline picture: if the red and blue points occupy different regions, the sets differ in feature space and a blind classifier will work; if they are interleaved, they do not.
2. The same points coloured by share score (a continuous colour map; STYLE.md keeps red/blue for member/non-member, so use a sequential grey-to-black or a viridis-like map and say so). If share follows the geometry of panel 1, the share score is reading the same axes as the features.
3. Target level, density: the ~35,000 windows projected with the dataset-level PCA loadings (so the two panels share axes), drawn as two overlaid kernel densities (red, blue) or hexbins; the within-dataset spread shows how much targets of one dataset overlap with the other set.
4. The decision picture: the LOO logistic probabilities from 3a plotted against the share score, one point per dataset, red/blue, with the two thresholds of row 3 drawn as lines. One glance says whether the two scores agree on which datasets are "obvious".

How to read it, written on the page: proximity in panel 1 means similar in the 40 features, not similar to the model; a member and a non-member sitting on top of each other is the good case for the share score only if their share scores differ.

#### 5. Decision rules, fixed before the run

Primary metric: the dataset-level blind AUC of 3a with domain **out**, LOO, permutation p. Secondaries, Holm-corrected within the family of three: 3a with domain in, 3b dataset-level blind AUC, 3c residual AUC. Descriptive: per-target blind AUC, the figure, the TPR points.

| blind AUC (3a, domain out) | reading |
|---|---|
| ≥ 0.70 | the share score's 0.763 is **not evidence of memory**: a feature classifier separates the sets about as well; the thesis reports the share result as "consistent with dataset differences" and the residual AUC becomes the number |
| 0.60 to 0.70 | the sets differ and the share score is partly reading that; quote the residual AUC (3c) as the model's contribution and say so |
| ≤ 0.60 with permutation p > 0.05 | the share score **contributes beyond the features**; the 0.763 stands, with the blind AUC and the residual reported next to it |
| any case where 3b (target level) is high while 3a is low | the per-target decision is feature-driven even though dataset descriptors are not: report both, the dataset level is the one that matches the attack's unit |

The residual rule: if the residual AUC's permutation p < 0.05, the model adds signal beyond the features regardless of the blind AUC; if not, it does not. These two numbers, blind AUC and residual AUC, go onto one talk slide next to 0.763.

What this control cannot do: it cannot find domain familiarity that no feature captures (Moghadasi 2026), so a low blind AUC does not prove that the share score reads memory rather than "Chronos is good at hourly energy data". That residual ambiguity is what rows 4, 16 and 18 are for.

#### 6. Compute

All CPU, on the Mac: feature extraction seconds, LOO fits seconds, the permutation test with the LOO loop inside a few minutes, the target-level gradient boosting a few minutes. GPUs add nothing to the decision. What GPUs could add, for the other designer: more non-member datasets (the FPR grid of row 3 and the fragility of a 43-row classifier both improve with more datasets, and GiftEvalPretrain has many unused ones), the full target population instead of 1,000 per dataset (shrinks the per-dataset interval, not the dataset count), and an embedding control from a disjoint-corpus model (3d). The first is the one that matters.

#### 7. Notebook outline: `notebooks/blind_baseline.ipynb`

Kernel "codec-ts (uv)". Reads `outputs/`, never measures. Small cells, each with a markdown line saying why.

1. **Why this notebook** (markdown): the question of section 0, the decision table of section 5 copied in before any number is shown.
2. Imports; paths; `MEM = ['seen']`, `NON = ['unseen']`; load `datasets_meta.csv`, `dataset_scores.csv`; print shapes and `head()`.
3. **The split as it stands**: the table of section 2 computed live (step × label, domain × label). Exploration cell: which domains have no member.
4. **Windows**: a function `windows(name)` returning the list of 64-value arrays for the scored targets (copy of `persistence()`'s access pattern), with a try/except that records datasets whose raw data are not on this machine; print the count per dataset and the number of NaN returns.
5. **Feature functions**, one cell each, each printed on one example window: `lag_acf(y, k)`, `spectral_entropy(y)`, `trend_seasonal_strength(y, period)`, `stability_lumpiness(y, tile=8)`, `crossings_flatspots(y)`, `catch22(y)` via `pycatch22.catch22_all`. Then `window_features(y, step)` that returns one dict.
6. **Per-target feature table**: loop over datasets, concatenate, attach `dataset`, `label`, `family`; join the per-target Δ (seed-averaged `same`) and `target_clipped` from `nh2_analysis.target_table`. Save to `outputs/nh2_analysis/blind_target_features.parquet`? No: notebooks do not write into `outputs/` (job results only); save to `data/blind_target_features.parquet` and say so.
7. **Dataset table**: median over targets of each feature, plus log step, log series, log datapoints, zero share, clipped share, domain one-hot; standardise; print the 43 × ~40 frame's `describe()`.
8. **PCA figure, panel 1 and 2** (dataset level): fit PCA, print explained variance and top loadings, draw red/blue labelled points, then colour by share.
9. **Panel 3** (target level) with the same loadings; densities.
10. **3a**: LOO logistic regression, domain out. Cell: the loop; cell: AUC, bootstrap interval; cell: permutation test (progress bar, 10,000 relabellings); cell: TPR at FPR 0 and 1/23 for the blind scores.
11. **3a, domain in**; **random forest** variant: same cells, shorter.
12. **3b**: per-target LOO-by-family gradient boosting with dataset weights; dataset blind scores; AUC, permutation, bootstrap; per-target AUC.
13. **3c**: residual of logit(share) on features, LOO; AUC and permutation.
14. **Panel 4**: blind probability vs share score, with the row-3 thresholds.
15. **The one table**: share AUC 0.763 and its interval | blind AUC (domain out) | blind AUC (domain in) | target-level blind AUC | residual AUC | members caught at FPR 0 and 1/23 for share and for blind. Then the decision rule applied, in a markdown cell written after the numbers appear (that cell is Ronald's).

Code sketches:

```python
def spectral_entropy(y):
    y = (y - y.mean()) / (y.std() + 1e-12)
    f, p = scipy.signal.welch(y, nperseg=min(32, len(y)))
    p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))

def strength(y, period):
    """Hyndman trend and seasonal strength from a simple moving-average decomposition
    (STL needs statsmodels; this keeps the dependency list short)."""
    if period is None or len(y) < 2 * period:
        return np.nan, np.nan
    trend = pd.Series(y).rolling(period, center=True, min_periods=1).mean().to_numpy()
    detr = y - trend
    seas = np.array([detr[i::period].mean() for i in range(period)])[np.arange(len(y)) % period]
    rem = detr - seas
    return (max(0, 1 - rem.var() / (y - seas).var()),
            max(0, 1 - rem.var() / detr.var()))

def window_features(y, step_seconds):
    period = {3600: 24, 86400: 7, 2419200: 12, 2505600: 12, 7862400: 4}.get(int(step_seconds))
    r1 = np.corrcoef(y[:-1], y[1:])[0, 1]
    rs = np.corrcoef(y[:-period], y[period:])[0, 1] if period and len(y) > 2 * period else np.nan
    ts, ss = strength(y, period)
    tiles = y[: len(y) // 8 * 8].reshape(-1, 8)
    feats = dict(lag1=r1, lag_s=rs, spec_ent=spectral_entropy(y), trend=ts, seasonal=ss,
                 stability=tiles.mean(1).var(), lumpiness=tiles.var(1).var(),
                 crossings=((y[:-1] - y.mean()) * (y[1:] - y.mean()) < 0).mean(),
                 flat=longest_run(np.diff(y) == 0), zeros=(y == 0).mean(),
                 log_scale=np.log(np.abs(y).mean() + 1e-9))
    c22 = pycatch22.catch22_all(list(y))
    feats.update(zip(c22["names"], c22["values"]))
    return feats
```

```python
def loo_scores(X, y, make_model):
    """One held-out probability per row; X standardised inside each fold."""
    out = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = make_model().fit((X[tr] - mu) / sd, y[tr])
        out[i] = m.predict_proba(((X[i] - mu) / sd)[None])[0, 1]
    return out

make_lr = lambda: LogisticRegression(C=0.1, max_iter=2000)
blind = loo_scores(X, lab, make_lr)
auc_blind = roc_auc_score(lab, blind)
perm = [roc_auc_score(lab_p, loo_scores(X, lab_p, make_lr))
        for lab_p in (rng.permutation(lab) for _ in range(N_PERM))]
p_blind = (np.sum(np.array(perm) >= auc_blind) + 1) / (N_PERM + 1)
```

For the target level, replace the LOO loop by leave-one-family-out groups (`GroupKFold` with one group per family, `n_splits = number of families`) and `sample_weight = 1 / n_targets_of_dataset`.

#### 8. Risks, alternatives, one recommendation

Risks. (1) 43 rows: any classifier can be lucky; the permutation test is the guard, and the decision table uses bands, not a point. (2) Domain is a label, not a measurement, and it already separates 13 of 23 non-members; the primary keeps it out, which understates what an informed attacker could do, so the domain-in number must be reported next to it. (3) A low blind AUC can hide familiarity the features miss (Moghadasi 2026); the residual analysis narrows this but does not close it. (4) The target-level classifier can overfit dataset identity through scale and zeros; leave-one-family-out and equal dataset weights are the guards. (5) Raw data for a few locally built datasets may not be on the Mac (`persistence()` already handles this); those datasets then drop from the feature table and the AUC is recomputed on what remains, stated as such.

Alternatives. (a) Das-style greedy selection on quantised feature bins, optimised for TPR at low FPR: cheap to add as a third classifier and the one most comparable to the paper; worth a cell, not a primary. (b) A matched-control design à la Yang 2026 instead of a classifier: pick for each member dataset the nearest non-member in feature space and compare share scores within pairs; it is a different control (difficulty-matched comparison), attractive and complementary, but with 43 datasets the matching is rough. (c) Drop the classifier and report only the PCA picture: not enough, the picture needs a number.

Recommendation: run 3a, 3b, 3c and the figure exactly as above, with (a) as an extra cell, and read the result against the decision table before anyone looks at which datasets moved. Nothing else first.


---

## Appendix B: the strict end and power (design)


Written 2026-12-16 from the saved NH2 files only (`outputs/nh2_analysis/`, `outputs/nh2_small_s5/`). No new measurement was run; every number below comes from `outputs/`. The design is analysis-only (one notebook, CPU); the last section says what a GPU run would change.

#### 0. One-paragraph summary

The share score of Chronos-T5-small separates the 20 member datasets from the 23 non-members with AUC 0.76, but at the strict end the picture is weak: with the threshold set so that no non-member dataset is flagged, 7 of 20 members are caught, and the bootstrap over targets puts that count anywhere between 0 and 10. The strict end is limited by five non-member datasets whose share is above 0.98 (m5, traffic, sz_taxi, favorita_sales, m_dense): context hurts almost every target there whether the model saw them or not. Per target, the attack is near chance at any strict threshold (TPR 0.2% at FPR 0.1%, 6.7% at 1%). The 20-vs-23 design can detect, at 80% power, a difference in mean share of about 0.19 (AUC about 0.70); it observed 0.09. The fine-tune test (E4) could detect a difference-in-differences of about 0.44 in share; it observed 0.13. So the honest sentence for the thesis is: the share score ranks datasets on average, it does not catch members confidently, and the dataset-level design has the power to see only large effects.

#### 1. Literature: how the strict end is reported and bounded

**Definition.** Carlini et al. 2022 (LiRA, arXiv 2112.03570, §III-B) argue that balanced accuracy and AUC are average-case metrics, that AUC is dominated by thresholds at FPR above 50% which no attacker would use, and that attacks should be reported as the true-positive rate at a fixed low false-positive rate (0.1%, 0.001%) and as a full ROC curve on log-log axes. Their running example: a loss attack with 60% accuracy is correct on only 48% of the 1% of examples it is most sure are members. The same argument in our talk is slides f2 and f5.

**Intervals.** Hayes et al. 2025 (arXiv 2505.18773, NeurIPS 2025) are the first LLM paper to put uncertainty on per-sample decisions: they retrain with different seeds and show that many per-sample membership calls are "statistically indistinguishable from a coin flip"; aggregate TPR at FPR hides this. Jebreel et al. 2026 (arXiv 2603.07567, PoPETs) re-evaluate LiRA with thresholds calibrated on shadow data rather than on the target data, under skewed priors (members 10% or less), and find that the set of records flagged at very low FPR is poorly reproducible across seeds, while the likelihood-ratio ranking is stable. Two lessons for us: (1) a threshold chosen on the evaluation set itself (our "highest non-member share") is optimistic, because it is tuned on the non-members it is then scored on; a held-out split of the non-members is the honest version; (2) the identity of the members caught matters as much as their count, so report which datasets are above the threshold and whether the set is stable under resampling. For the interval on a count of k successes out of 20 the standard choice is the Clopper-Pearson exact binomial interval; for a quantity that depends on resampled targets inside each dataset, a bootstrap over targets within dataset (dataset-level) or a cluster bootstrap over datasets (per-target level), because targets of one dataset are not independent.

**Power statements.** Shihab, Akter, Sharma 2026 (arXiv 2608.07914) give the detectability rule for contamination audits: with m items of which a fraction α was seen, detectability scales as α·ρ·√m, where ρ is the separability (efficacy, mean gap over clean standard deviation) of the detector; "no evidence" without a power statement is uninterpretable. Haghifam, Smith, Ullman 2025 (arXiv 2508.19458) show, in a Gaussian setting, that an attacker can need many more reference samples than the trainer used, so a weak result can be a sample-size result. Tong, Ye, Zarifzadeh, Shokri 2025 (DUCI, ICLR 2025) put a central-limit interval on a dataset-level estimate by treating per-record corrected guesses as approximately independent and checking the pairwise covariance; their interval width shrinks with the number of records. Maini et al. 2024 (dataset inference, arXiv 2406.06443) report a p-value from a t-test over aggregated per-document features against a held-out validation set, no FPR point. Puerto et al. 2025 (arXiv 2411.00154) report AUC at each aggregation level, with the square-root-like gain from pooling.

**What the time-series papers reported.** Yang, Sehgal, Bayati 2026 (arXiv 2611.35071): AUROC 0.48–0.50 for four loss-based scores on rain gauges, plus an upper bound on the membership gap in cross-entropy (one-sided 97.5% limit below 5.2%), which is a power-style statement, the only one in the TS literature. Johansson et al. 2025 (arXiv 2509.04169): AUC per attack, online LiRA 0.55–0.85, offline 0.44–0.56; no TPR at low FPR in the card. TSFMAudit: AUROC per dataset and per unit; our head-to-head page (`docs/tsfmaudit-comparison.html`) already notes that blind baselines on their labels reach 0.72–0.86. Nobody in TS has reported TPR at low FPR; row 3 would be the first.

#### 2. What we already know from the saved files

##### 2a. Dataset level, Chronos-T5-small, share score (global contexts, first value left out)

Threshold placed at the k-th highest non-member share; members strictly above it are "caught".

| rule | threshold | members caught / 20 | Clopper-Pearson 95% on the proportion |
|---|---|---|---|
| FPR 0/23 (no non-member flagged) | share > 0.998 | 7 | 0.15–0.59 |
| FPR 1/23 | share > 0.991 | 10 | 0.27–0.73 |
| FPR 2/23 | share > 0.990 | 11 | 0.32–0.77 |

The same for the two secondary scores:

| score | FPR 0/23 | FPR 1/23 | FPR 2/23 | AUC |
|---|---|---|---|---|
| share (primary) | 7 | 10 | 11 | 0.763 |
| share, matched contexts | 9 | 9 | 10 | 0.747 |
| median Δ (seen lower) | 6 | 7 | 11 | 0.761 |

The members caught at FPR 0 are ushcn_daily, mexico_city_bikes, uber_tlc_hourly, taxi_30min (share 1.000) and kdd_cup_2018, electricity_15min, electricity_hourly (0.999). The non-members that set the threshold: m5 (0.998), traffic (0.991), sz_taxi (0.990), favorita_sales (0.987), m_dense (0.984). Five non-members above 0.98 is the whole story of the strict end: these are datasets where the context hurts essentially every target regardless of training, the time-series version of Watson's "easy non-member".

Bootstrap over targets within each dataset (1000 draws; resample a dataset's targets with replacement, recompute its share, re-place the threshold):

| rule | median members caught | 2.5–97.5% |
|---|---|---|
| FPR 0/23 | 7 | 0–10 |
| FPR 1/23 | 10 | 5–12 |
| FPR 2/23 | 11 | 9–13 |
| AUC | 0.759 | 0.733–0.778 |

The FPR-0 count can be zero in a resample because several members and the top non-member sit within one or two targets of each other at share 0.998–1.000; at n = 1000 the binomial standard deviation of a share near 0.99 is about 0.003, the same size as the gaps between the top datasets. So "7 at zero false positives" is a point estimate with almost no precision.

##### 2b. Per target

Per target the attack statistic is −Δ_same (the mean over 5 context draws of the drop in mean log-probability of the target's 63 scored values when a same-dataset context is prepended; members have the more negative Δ). Members are the 17,777 targets of the 20 seen datasets, non-members the 13,007 targets of the 23 unseen datasets. Computed from `target_table(path, skip=1)` in `src/nh2_analysis.py`, which reads `logprobs/<dataset>.parquet` (one row per target, run and condition, a 64-float log-prob array per row, `condition == "none"` being the no-context baseline).

| quantity | value |
|---|---|
| per-target AUC | 0.699 |
| TPR at FPR 0.1% | 0.24% (threshold −Δ > 1.93) |
| TPR at FPR 1% | 6.7% (−Δ > 1.00) |
| TPR at FPR 5% | 21.8% (−Δ > 0.62) |
| TPR at FPR 10% | 35.4% (−Δ > 0.45) |
| P(Δ < 0), members | 0.927 |
| P(Δ < 0), non-members | 0.883 |

Cluster bootstrap over datasets (300 draws, resampling member datasets and non-member datasets separately): TPR at 1% FPR 0.016–0.170, at 5% FPR 0.092–0.453. The intervals are wide because the per-target distribution is dominated by a few datasets with heavy tails. The "Δ < 0" rule used by the share score is itself a per-target attack with FPR 88% and TPR 93%: it flags almost everything, which is why only the dataset-level aggregate carries information.

##### 2c. Other Chronos-T5 sizes (same rule, share score)

| size | AUC | FPR 0/23 | FPR 1/23 | FPR 2/23 |
|---|---|---|---|---|
| mini | 0.728 | 7 | 7 | 7 |
| small | 0.763 | 7 | 10 | 11 |
| base | 0.792 | 5 | 10 | 11 |
| large | 0.824 | 7 | 8 | 15 |

Size raises the AUC monotonically and does not move the strict end: at zero false positives every size catches 5–7 of 20. The gain from size is in the middle of the curve (large catches 15 at two false positives), which is consistent with "more members lifted above the bulk of non-members, but the top non-members stay at the top". Note the matched-context share on large catches 0 at FPR 0 because one non-member reaches share 1.000 there.

##### 2d. Power, from the observed spread

Share scores among the 23 non-members: mean 0.81, standard deviation 0.25; among the 20 members: mean 0.90, sd 0.25 (the spread is driven by the few low-share datasets: nn5_daily, saugeenday, exchange_rate, m4_daily, rideshare). With pooled sd 0.248 and a two-sample comparison of 20 vs 23:

| test | detectable difference of mean share at 80% power | equivalent AUC |
|---|---|---|
| one-sided (as pre-registered) | 0.19 | 0.70 |
| two-sided | 0.21 | 0.73 |

Formula: Δ_detect = (z_{1−α} + z_{0.8}) · sd · √(1/20 + 1/23); AUC ≈ Φ(Δ/(sd·√2)) under equal-variance normal scores. Observed difference 0.09 (AUC 0.76 on ranks, which the heavy tails make larger than the normal approximation suggests). Reading: the design is powered for large effects only; an AUC below about 0.70 would have been reported as a null with no way to tell "no leakage" from "no power".

Fine-tune test (E4, `report_e4.txt`): 12 group datasets, per-dataset difference-in-differences of the share score (trained copy's change on its own group minus its change on the other group), mean +0.13, sd 0.61, exact one-sided permutation over the 924 group assignments, p 0.10. Detectable effect at 80% power: about 0.44. The observed 0.13 is a third of what the design can see; the dose-response rows (250 to 16000 steps) show the effect growing with dose but never reaching it. This is row 12's missing sentence: the E4 null is uninformative below a difference-in-differences of roughly 0.4.

What more targets buy at dataset level: the share of a dataset with 1000 targets has binomial sd about 0.01 at share 0.9 and 0.003 at 0.99; the between-dataset spread (0.25) is twenty-five times larger. More targets per dataset therefore sharpen each dataset's share but do nothing for the dataset-level test, whose noise is between datasets. What would help the dataset-level strict end is more non-member datasets (next section) and, for the AUC, more datasets of both kinds.

#### 3. Design

##### 3a. Dataset level (primary for row 3)

Score: share score per dataset, global contexts, first value left out, exactly as the pre-registered NH2 primary; 20 members vs 23 non-members (the cousins and the 2026 twins are excluded as in the main report).

Report, for FPR = 0/23, 1/23, 2/23: the threshold, the members caught (count and names), a Clopper-Pearson 95% interval on the count, and the bootstrap-over-targets interval on the count (1000 draws, seed 0). Also the full dataset-level ROC with the 43 points marked (member red, non-member blue), on linear axes; a log-log ROC is meaningless with 23 negatives and is not drawn at this level.

Honest threshold (Jebreel's point): a leave-one-out variant in which the threshold is placed on 22 non-members and the 23rd is scored, repeated 23 times, gives the held-out false-positive count at each nominal FPR; report it next to the in-sample numbers. Expect the held-out FPR at "nominal 0" to be about 1/23 to 2/23, because the five non-members above 0.98 are interchangeable.

Stability of the caught set: across the 1000 bootstrap draws, the frequency with which each member dataset is above the FPR-0 threshold; report the datasets with frequency above 0.9 as "confidently caught" (expected: the four at share 1.000) and the rest as "at the threshold".

##### 3b. Per target (secondary)

Attack statistic −Δ_same per target; members the targets of the 20 seen datasets, non-members the targets of the 23 unseen. Report TPR at FPR 0.1%, 1%, 5%, 10%, with the threshold in −Δ, the per-target AUC, and the log-log ROC (FPR 10⁻⁴ to 1). Interval: cluster bootstrap over datasets (resample the 20 member datasets and the 23 non-member datasets with replacement, 1000 draws), because targets inside a dataset share the dataset's contexts and scale and are not independent. State in the notebook that the per-target numbers are descriptive: the pre-registered claim of NH2 was dataset-level, and the per-target attack was never claimed to work.

Two more per-target views that cost nothing and explain the dataset-level picture: (1) the same per-target ROC restricted to the five high-share non-members vs all members, to show that these datasets' targets are indistinguishable from member targets; (2) per-dataset histograms of −Δ for the two groups of five (top members, top non-members) on one axis.

##### 3c. The FPR floor

With N non-member datasets the smallest reportable non-zero FPR is 1/N. For FPR 1% at dataset level, 100 non-member datasets; for 0.1%, 1000. Neither is reachable with named datasets (the GIFT-Eval and chronos_datasets pools together hold a few dozen clean non-members). The realistic step is from 23 to about 40–50 non-members, which brings the floor from 4.3% to 2–2.5% and, more usefully, turns "7 caught at zero false positives" into a count against a threshold that is no longer set by a handful of datasets. The alternative is to lower the unit: units of (dataset, part) or (dataset, series group) give more non-member units (part_scores.csv already has 45 parts for the composite datasets), at the cost of units that are not independent; report it as a secondary with a cluster bootstrap.

##### 3d. Power statement for row 12

Report two sentences with the numbers of §2d: the 20-vs-23 design detects a mean-share difference of 0.19 (AUC about 0.70) at 80% power one-sided; the E4 design detects a difference-in-differences of 0.44 in share at 80% power, and the observed effects were 0.09 and 0.13. Add the Shihab form: for a per-dataset efficacy ρ (mean gap over non-member sd) the test's detectability scales as ρ·√(number of datasets), so doubling the datasets buys a factor 1.4 in effect size.

#### 4. Pre-registration (write into the notebook header before running)

Primary: members caught at FPR 0/23 by the share score, with the bootstrap interval; the pre-stated reading rule is: "catches members confidently" if the lower end of the bootstrap interval is at least 5 (a quarter of the members, with no non-member flagged) and the leave-one-out held-out FPR at that threshold is at most 1/23; "ranks on average only" otherwise. From §2a the expected outcome is "ranks on average only" (lower end 0).

Secondaries, reported without multiplicity correction and labelled descriptive: FPR 1/23 and 2/23 counts; matched-context share and median Δ at the same rules; per-target TPR at 0.1/1/5/10%; the four model sizes.

No Holm: there is one primary and it has a reading rule rather than a p-value. The permutation p of the AUC is already reported in NH2 and is not recomputed.

#### 5. What the GPUs would change (short; design A covers the job)

- More non-member datasets: the only lever on the dataset-level strict end (§3c). Each new dataset is one NH2 job slice: 1000 targets × 5 draws × 5 conditions on Chronos-T5-small is minutes on a Blackwell; 30 new datasets fit in one short job. Candidates must be clean non-members (not in any Chronos training list, no overlap with the 2026 twins' sources) and must span the same frequencies and domains as the members, or the blind baseline (design A) will explain the result.
- All targets instead of 1000 per dataset: sharpens each share by a factor √(n/1000); irrelevant to the dataset-level test (§2d), relevant only to the per-target numbers and to the top-of-ranking ties (a share of 0.998 at n = 1000 becomes 0.9983 ± 0.001 at n = 10,000, which would resolve whether m5 really sits above the 0.999 members).
- More context draws (5 → 20): shrinks the per-target Δ noise; same comment.
- Sizes: already measured; size does not move the strict end (§2c), so no new size runs for row 3.

#### 6. Notebook outline: `notebooks/tpr_low_fpr.ipynb`

Reads `outputs/` only; never measures; Ronald runs it. Small cells, one step each.

1. Markdown: what this notebook answers (rows 3 and 12), the pre-registration of §4, and the vocabulary: FPR, TPR, threshold, "members caught".
2. Code: imports; `ROOT`; load `outputs/nh2_analysis/dataset_scores.csv`; keep `label in {seen, unseen}`; `print(D.shape); D.head()`.
3. Markdown: the share score recap (what one number per dataset measures, chance level: a non-member's share is not 0.5, it is whatever context does to an unseen dataset, here 0.81 on average).
4. Code: sort by share, show the 43 rows with labels (the table of §2a).
5. Code: `caught_at(scores_m, scores_n, k)` returning threshold and count; print the three rules.
6. Code: Clopper-Pearson via `scipy.stats.beta`; print intervals.
7. Markdown: why a bootstrap over targets, and why not over datasets at this level.
8. Code: load per-target Δ for the 43 datasets via `src.nh2_analysis.target_table(path, skip=1)`; cache to `outputs/nh2_analysis/target_deltas.parquet` if absent (columns dataset, label, target, delta_same); `print(len)`, `head()`.
9. Code: bootstrap over targets within dataset, 1000 draws, seed 0; interval on the counts at k = 0, 1, 2 and on the AUC; frequency per member of being above the FPR-0 threshold.
10. Code: leave-one-out held-out FPR: for each non-member j, threshold on the other 22, record whether j is flagged; print the held-out false-positive count at nominal 0, 1, 2.
11. Code: dataset-level ROC, linear axes, 43 points, member red (`#c0392b`-like per STYLE.md) and non-member blue; mark the three thresholds.
12. Markdown: per-target level, what the attack statistic is, why it is descriptive.
13. Code: `tpr_at(scores_m, scores_n, fpr)` via `np.quantile(scores_n, 1 − fpr)`; print at 0.001, 0.01, 0.05, 0.1 with thresholds; per-target AUC.
14. Code: cluster bootstrap over datasets, 1000 draws; intervals.
15. Code: log-log ROC per target (`np.logspace(-4, 0)` grid; plot TPR vs FPR, both axes log; diagonal for chance).
16. Code: the five high-share non-members vs all members: per-target AUC and histograms of −Δ.
17. Code: the same dataset-level rules for `dataset_scores_{mini,base,large}.csv`; the table of §2c.
18. Markdown + code: power. Pooled sd of share among members and non-members; detectable difference at 80% power (one- and two-sided) and its AUC equivalent; the E4 difference-in-differences values (parse the per-dataset table in `report_e4.txt` or recompute from `outputs/nh2_e4_s5` with `target_table`), their sd, the detectable effect.
19. Markdown: the two power sentences, filled in; and the reading of the primary against the pre-stated rule.
20. Code: write `outputs/nh2_analysis/tpr_low_fpr.csv` (one row per rule and score, with intervals) and `figures/tpr_low_fpr_roc.png`, `figures/tpr_low_fpr_loglog.png`.

Code sketches:

```python
def caught_at(m, n, k):
    """threshold at the (k+1)-th highest non-member score; members strictly above are caught"""
    thr = np.sort(n)[::-1][k]
    return thr, int((m > thr).sum())

def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi

def bootstrap_counts(deltas_by_dataset, labels, draws=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = {0: [], 1: [], 2: []}
    for _ in range(draws):
        share = {d: (rng.choice(v, len(v)) < 0).mean() for d, v in deltas_by_dataset.items()}
        m = np.array([share[d] for d in share if labels[d] == "seen"])
        n = np.array([share[d] for d in share if labels[d] == "unseen"])
        for k in out:
            out[k].append(caught_at(m, n, k)[1])
    return {k: np.percentile(v, [2.5, 50, 97.5]) for k, v in out.items()}

def tpr_at(m, n, fpr):
    thr = np.quantile(n, 1 - fpr)
    return float((m > thr).mean()), float(thr)

def loglog_roc(m, n, ax):
    grid = np.logspace(-4, 0, 200)
    ax.plot(grid, [tpr_at(m, n, f)[0] for f in grid], color="#c0392b")
    ax.plot(grid, grid, ls="--", color="#999")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
```

Expected run time on the Mac: the per-target load of 43 parquet files (about 20k rows each) is under a minute; the bootstraps are seconds.

#### 7. Risks, alternatives, recommendation

Risks. (1) The in-sample threshold flatters the strict end; the leave-one-out variant will show one or two held-out false positives at "nominal zero", and the thesis must report that version. (2) The dataset-level count has almost no precision (interval 0–10 at FPR 0); the result is a statement about the shape of the ranking, not a measured TPR. (3) The per-target intervals are wide because a few datasets dominate; cluster bootstrap is the right tool but will say "between 2% and 17% at 1% FPR", which readers may misread as a usable attack. (4) Power statements rest on a normal approximation over 20 and 23 heavily skewed scores; present them as rough.

Alternatives. (a) Report only the dataset-level numbers and skip per target: loses the clearest explanation of why the strict end fails (the five easy non-members). (b) Replace the FPR-0 rule with "FPR ≤ 1/23" as primary: more stable, but it hides that the top non-member is above most members. (c) Spend GPU time on 30 more non-member datasets before computing anything: wrong order, since the current files already answer the question and the new datasets would only refine the floor.

Recommendation. Write and run the notebook now from the saved files (one day). The expected reading of the primary is "ranks on average only", with 7 of 20 caught at zero false positives and an interval reaching zero, and the two power sentences. Then decide with design A whether the five easy non-members are explained by series features; if they are, the strict-end failure and the blind baseline are the same finding, and the GPU time should go to a non-member pool that matches the members on those features rather than to more of the same.


---

## Appendix C: what the GPUs can add (design)


Scope: counterparts rows 2 (blind baseline) and 3 (TPR at low FPR, power). Design only; no job was submitted, no repo file edited. Written 2026-12-16 from the saved NH2 outputs, run records, job scripts and `src/`.

#### 1. What exists

**The NH2 runs (2026-11-12/13).** `src/measure_nohist.py`, config per job in `jobs/nh2_*.json`, written by `jobs/make_nh2_configs.py`. Setting: scale S5 (target and each context binned with their own mean |value|), no own history, CoDeC's set-up (target alone vs one other datapoint in front), target = the first 64 values of a datapoint, all 64 scored with teacher forcing, first value left out in the analysis.

| run | model | datasets | conditions | runs (context draws) | windows | model throughput | job duration | peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| nh2_small_s5 | chronos-t5-small (46 M) | 50 | same, same_part, other, noise, shuffled | 5 | 941,122 | 1,132 windows/s | 19 min | 9.1 GB |
| nh2_mini_s5 | mini (20 M) | 50 | same, same_part, other | 5 | 579,152 | 1,970 /s | 9 min | 8.8 GB |
| nh2_base_s5 | base (200 M) | 50 | same, same_part, other | 5 | 579,152 | 313 /s | 35 min | 13.8 GB |
| nh2_large_s5 | large (710 M) | 50 | same, same_part, other | 5 | 579,152 | 109 /s | 93 min | 17.4 GB |
| nh2_e4_s5, nh2_e4_doses_s5 | small + fine-tuned copies | 16 | as above | 5 | | | 16 min, (doses) | |

All fp32, `allow_tf32 = False`, batch 256 (128 for large), one target seed (2). Jobs ran with `--cpus 8 --mem 64`.

**Targets.** Up to 1,000 target datapoints per dataset (all usable ones if fewer; a dataset needs at least 30). A series is cut (held-out tail H removed for in-domain datasets, first 64 values skipped) into consecutive pieces of 512; pieces of at least 100 values are datapoints; a datapoint is a target if its first 64 values are observed and not constant. 36 of the 50 datasets hit the cap of 1,000; the small ones are ett1 34, ett2 34, nn5_daily 41, saugeenday 47, m4_yearly 114, exchange_rate 120, restaurant 136, rideshare 142, covid_deaths 198, fred_md 214, uber_tlc_daily 262, wiki_pageviews_2026 299, sz_taxi 312, favorita_sales 316, bizitobs_service 323, tourism_monthly 365.

**Windows per dataset.** `n_targets × (1 + runs × conditions)`: 26,000 with five conditions, 16,000 with three. So one 1,000-target dataset costs, inside the model: mini 8 s, small 14 s (23 s with the two sanity conditions), base 51 s, large 147 s. The small job spent 831 of its 1,147 s inside the model; the rest is model loading, data loading and context construction on the CPU.

**Saved per target** (`outputs/nh2_<size>_s5/<model>/seed2/logprobs/<dataset>.parquet`, one row per target × run × condition, plus the `none` row): the 64 per-step log-probabilities, the scale, the number of context values, the clipped shares, and where the context came from (dataset, series, start, part, fallback flag). `targets/<dataset>.parquet` gives each target's series index, start and datapoint length, so the raw values of every scored window can be re-read from the data cache. The no-context log-probability of every target (the "loss baseline", AUC 0.48) is therefore already on disk for every dataset and every size.

**The sets.** 20 member datasets, 23 non-member, 3 cousins (M4 quarterly and yearly, weather) reported separately, 4 twins (2026 data of member sources) reported separately. The member set is heavy in hourly energy and transport (electricity_hourly, electricity_15min, london_smart_meters, wind_farms_hourly, solar_1h, taxi_30min, taxi_1h, uber_tlc_hourly, mexico_city_bikes, pedestrian_counts, rideshare, kdd_cup_2018) plus daily and coarser M4, uber_tlc_daily, temperature_rain, ushcn_daily, wiki_daily_100k, m4_weekly, m4_monthly. The non-member set holds retail (m5, dominick, favorita, restaurant), finance and economics (nn5, exchange_rate, fred_md), cloud (bitbrains ×2, bizitobs, boom), healthcare and tourism, and only six hourly transport or energy sets (traffic, loop_seattle, sz_taxi, m_dense, pems08 at 5 min, australian_electricity at 30 min, ercot, ett1, ett2). That imbalance is the blind baseline's opening.

**Already fetched, never scored in NH2** (local Parquet in `data/extra/`, loaders in `src/fetch_data.py`, catalogue entries in `ts_data.EXTRA_CATALOGUE` and `TWIN_CATALOGUE`): quitobench_hourly (517 hourly series, cloud), sg_carpark (354 hourly, transport), energinet_2026 (33 hourly, energy), usgs_discharge_2026 (5 hourly, nature), and eight twins of member sources with 2026 data: uber_tlc_hourly_2026 (260), uber_tlc_daily_2026 (260, 273 days), taxi_30min_2026 (150), pedestrian_counts_2026 (83), ushcn_daily_2026 (474, 304 days), temperature_rain_2026 (378, 304 days), kdd_cup_london_2026 (13), wind_farms_hourly_2026 (458). Twelve datasets at zero acquisition cost, eleven of them non-members matched in frequency and domain to members.

#### 2. Candidate runs

The GPU cost of scoring is minutes per dataset. The binding cost is data: finding, loading and labelling datasets that are certainly outside Chronos-T5's corpus and that match the member set in frequency and domain. Every run below is therefore a data decision first.

##### (a) More and better-matched non-members, and the missing members

**What it buys for row 3.** With 23 non-members the smallest non-zero false-positive rate is 1/23 (4.3%). Every non-member added lowers that floor and tightens the permutation test. With about 45 non-members the floor is 2.2%. It will never reach the 0.1% of the text papers; the honest statement is that the dataset-level strict end is coarse by nature, and the per-target strict end (thousands of targets) is where sub-percent rates exist.

**What it buys for row 2.** A blind classifier wins where the two sets differ in frequency, domain, length or scale. The way to make the blind baseline a fair test is not more non-members, it is non-members that look like the members: hourly energy, hourly transport, hourly and daily weather, daily counts. If the share score still separates when the sets are matched, the blind classifier has nothing to use. If it stops separating, that is the finding.

**Non-member candidates.** Certainty rule: a dataset is a non-member of Chronos-T5 only if it is absent from Table 3 of the Chronos paper (the 28 training datasets plus the two benchmarks; `src/labels.py` and `ts_data` carry those labels) and is not the same source as a member at another frequency or period ("cousin", left out of the AUC as in NH2). GiftEvalPretrain and GIFT-Eval datasets outside Table 3 are the natural pool: GIFT-Eval's pretraining corpus was built to be disjoint from its benchmark, not from Chronos, so every candidate was checked against Table 3 by name and source.

| candidate | source | series | step | domain | matches which members | status | note |
|---|---|---|---|---|---|---|---|
| uber_tlc_hourly_2026 | local twin | 260 | h | transport | uber_tlc_hourly, taxi_1h | fetched | non-member data of a member source: the hardest control |
| taxi_30min_2026 | local twin | 150 | 30 min | transport | taxi_30min, london_smart_meters | fetched | |
| pedestrian_counts_2026 | local twin | 83 | h | transport | pedestrian_counts | fetched | |
| wind_farms_hourly_2026 | local twin | 458 | h | energy | wind_farms_hourly, solar_1h | fetched | |
| kdd_cup_london_2026 | local twin | 13 | h | nature | kdd_cup_2018 | fetched | 13 series × 7,296 values ≈ 180 targets |
| ushcn_daily_2026 | local twin | 474 | D | nature | ushcn_daily, temperature_rain | fetched | 304 days: one datapoint per series |
| temperature_rain_2026 | local twin | 378 | D | nature | temperature_rain | fetched | one datapoint per series |
| uber_tlc_daily_2026 | local twin | 260 | D | transport | uber_tlc_daily | fetched | 273 days: one datapoint per series |
| quitobench_hourly | local, new source | 517 | h | cloud | (adds hourly non-members) | fetched | |
| sg_carpark | local, new source | 354 | h | transport | pedestrian_counts, mexico_city_bikes | fetched | |
| energinet_2026 | local, new source | 33 | h | energy | electricity_hourly | fetched | 33 × 6,022 values ≈ 400 targets |
| usgs_discharge_2026 | local, new source | 5 | h | nature | | fetched | 5 × 7,296 ≈ 70 targets; keep, flag as small |
| bdg-2 (bear, fox, panther, rat) | GiftEvalPretrain | 91 / 135 / 105 / 280 | h | energy (building meters, 2016–17) | electricity_hourly, london_smart_meters | to fetch | four sites of one source: score as four datasets, one score per source family in the family check; BDG-2 is MIT-licensed |
| bull, hog | GiftEvalPretrain | 41 / 24 | h | energy (buildings) | same | to fetch | small; merge with bdg-2 into one "buildings" family |
| gfc12_load, gfc17_load | GiftEvalPretrain | 20 / 8 | h | energy (GEFCom load) | electricity_hourly | to fetch | few long series: 20 × 4 years ≈ 1,300 datapoints |
| kdd2022 | GiftEvalPretrain | 134 | 10 min | energy (wind turbines, Baidu KDD Cup 2022) | wind_farms_hourly | to fetch | aggregate to hourly mean in the loader (as sg_carpark); ~245 days per turbine |
| PEMS04, PEMS_BAY, LOS_LOOP | GiftEvalPretrain | 307 / 325 / 207 | 5 min | transport (road sensors) | pems08 (unseen) and, after hourly aggregation, taxi_1h, traffic | to fetch | Chronos's `traffic` is PEMS-SF 2015–16 (Benchmark II, not training): no member is PeMS data |
| largest_2021 | GiftEvalPretrain | 8,548 | 5 min | transport (LargeST, California) | as above | to fetch, cap 1,000 series | same source family as PEMS04/PEMS_BAY; one family |
| SHMETRO, BEIJING_SUBWAY_30MIN, HZMETRO | GiftEvalPretrain | 288 / 276 / 80 | 15 / 30 / 15 min | transport (metro ridership) | taxi_30min, pedestrian_counts | to fetch | three cities, one family |
| china_air_quality | GiftEvalPretrain | 437 | h | nature (air quality 2014–15, many cities) | kdd_cup_2018 | to fetch, **cousin** | KDD Cup 2018 holds Beijing and London 2017–18; station overlap with Beijing is likely, period differs. Label cousin, report separately; `beijing_air_quality` (12 series, UCI 2013–17) is excluded outright |
| oikolab_weather | GiftEvalPretrain | 8 | h | nature (weather, 8 stations) | weatherbench_hourly (member, see below), era5_2026 | to fetch | 8 × long ≈ 100+ datapoints |
| subseasonal | GiftEvalPretrain | 862 | D | nature (US daily temperature/precip grid) | ushcn_daily, temperature_rain | to fetch | Microsoft subseasonal data, NOAA-derived; not ERA5; source differs from USHCN (stations vs grid) |
| covid_mobility | GiftEvalPretrain | 362 | D | web/mobility (Google 2020) | wiki_daily_100k, uber_tlc_daily | to fetch | |
| project_tycho | GiftEvalPretrain | 1,258 | W | healthcare (US disease counts) | m4_weekly | to fetch, cap 1,000 | long weekly series |
| cdc_fluview_ilinet | GiftEvalPretrain | 75 | W | healthcare | m4_weekly | to fetch | |
| godaddy | GiftEvalPretrain | 3,135 | M | economics (microbusiness density) | m4_monthly | to fetch | monthly series are short (≈ 40 values): likely below the 164-value floor; check at fetch, probably drop |
| vehicle_trips_with_missing | GiftEvalPretrain | 329 | D | transport (NYC for-hire 2015) | uber_tlc_daily | **exclude** | same source and period as the member uber_tlc_daily |
| extended_web_traffic, kaggle_web_traffic_weekly, wiki-rolling_nips | GiftEvalPretrain | | D/W | web | | **exclude** | Wikipedia pageviews: the member wiki_daily_100k's source |
| lcl, london_smart_meters_with_missing, taxi_30min, uber_*, rideshare, traffic_hourly, m5, fred_md, nn5, tourism, m1/m3, weather, pedestrian_counts, solar_power, wind_power, spain, elecdemand, cif, australian_electricity_demand | GiftEvalPretrain | | | | | **exclude** | either Chronos members under another name (lcl = London smart meters; spain = Spanish energy and weather; solar/wind power are the Chronos solar/wind sources) or already in the NH2 sets |
| azure_vm_traces_2017, borg_cluster_data_2011, alibaba_cluster_trace_2018 | GiftEvalPretrain | huge (3–15 GB) | 5 min | cloud | bitbrains, boom (both non-members) | skip | adds cloud non-members, which the set already has; not matched to any member |
| jena_weather (GIFT-Eval), us_births, bizitobs_application, solar/H | GIFT-Eval | 1 station / 1 series / few / 137 | 10 min / D / h | | | skip or ambiguous | jena is one station of 21 variables; us_births one series; solar/H may be the Chronos solar plants (already labelled ambiguous) |

**Member candidates not yet scored** (all in Table 3, all on `autogluon/chronos_datasets`):

| candidate | group | series | step | domain | matches which non-members | size | note |
|---|---|---|---|---|---|---|---|
| weatherbench_hourly, variable 2m_temperature | pretraining-only | grid points (thousands) | h | nature | oikolab_weather, era5_2026 (twin), subseasonal | one of 10 variable folders; cap 2,000 series by seeded draw | the only hourly weather member; ERA5-derived, so era5_2026 is its twin and stays a twin |
| weatherbench_daily, 2m_temperature | pretraining-only | grid points | D | nature | subseasonal, ushcn_daily_2026 | 19 GB for all variables; read one variable's files only | |
| solar (5 min) | pretraining-only | 5,166 plants | 5 min | energy | PEMS04/PEMS_BAY (5 min) | 1.5 GB | the member at 5 min; solar_1h is its hourly aggregate (already a member) |
| wind_farms_daily | pretraining-only | 337 | D | energy | | 0.6 MB | left out of NH1 under the old window rule (< 30 targets); under the datapoint rule each series gives one datapoint: ≈ 300 targets |
| electricity_weekly | in-domain | 321 | W | energy | project_tycho, cdc | 0.3 MB | 156 weeks − 64 − H gives < 100 values: no datapoint. Stays out |
| brazilian cities temperature, spanish energy and weather, solar (5 min) variants | pretraining-only | | | | | not on the Hugging Face repo as separate folders | only inside `training_corpus` (the released TSMixup/KernelSynth mixture); not usable as named datasets |

**Resulting sets (pre-registered before any new score).** Members 20 + 4 (weatherbench_hourly, weatherbench_daily, solar, wind_farms_daily) = 24. Non-members 23 + 11 fetched (8 twins, quitobench, sg_carpark, energinet; usgs flagged small) + about 14 new families from GiftEvalPretrain (bdg-2 ×4 and bull/hog as one family, gfc ×2, kdd2022, PEMS ×3 + largest as one family, metro ×3 as one family, oikolab, subseasonal, covid_mobility, project_tycho, cdc) = about 48 named non-member datasets in about 36 source families. Cousins reported separately: china_air_quality joins M4 quarterly/yearly and weather.

The twins change the AUC's meaning. In NH2 they were reported descriptively (two of four scored like their member sources). Pre-register two AUCs: primary without twins (as NH2, comparable), secondary with the eight twins and the four NH2 twins as non-members. The second is the honest number for an auditor who cannot assume a non-member comes from an unfamiliar source, and it is the one the blind baseline is fitted on as well.

**Cost.** About 30 new datasets × 1,000 targets. Small with five conditions: 30 × 23 s ≈ 12 min of model time, 20 min job. Mini 4 min, base 26 min, large 74 min (three conditions). Total about 2.1 GPU-hours, 1.5 hours wall-clock on two GPUs.

##### (b) All targets, and more context draws

**All targets.** The share score is a proportion; with 1,000 targets its sampling standard deviation is at most 0.016 (at share 0.5) and 0.003 near the shares the datasets actually show (0.75–1.00). Between-dataset spread is 0.07–1.00. Raising the cap would not move any dataset's rank, and the bootstrap interval of the AUC (0.732–0.779) is set by the datasets with fewer than 150 targets, which are capped by their data, not by the cap. Cost of lifting the cap entirely: dominick alone has 100,014 series (≈ 1.7 M datapoints); m5 30,490 series. Verdict: keep the cap of 1,000 for the dataset-level numbers.

For the **per-target** strict end (row 3's second table: an attack that calls a single target a member when Δ < 0), more targets do matter, since the 0.1% rate needs at least a few thousand non-member targets per bin. Non-member targets already available: 23 datasets × up to 1,000 ≈ 15,000, enough for a pooled 0.1% (15 false positives). Per dataset, 1,000 gives a floor of 0.1% with one false positive, which is the limit of what can be said. So: no cap change.

**More context draws.** CoDeC averages Δ over 5 draws; single draws give about twice the share on non-member data (CLAUDE.md). Draws reduce per-target noise, which is what the per-target strict end measures. Going from 5 to 10 draws halves that variance and costs a factor 2 in windows: small, all 80 datasets, three conditions, 10 draws: 80 × 1,000 × 31 = 2.5 M windows ≈ 37 min of model time. Recommended as a separate secondary job on small only (`nh3_small_d10`), with the first five draws reproducing NH2's contexts exactly (the context seed is `(dataset, target seed, run, target)`, so runs 0–4 are unchanged and runs 5–9 are new). The dataset-level analysis keeps 5 draws for comparability; the per-target table uses 10.

##### (c) Chronos-T5 mini, base and large on the new datasets

Yes, and it is cheap (mini 4 min, base 26 min, large 74 min for the new datasets alone). The sizes table (AUC 0.73 → 0.82 with size) is a thesis result and must cover the same datasets at every size, and row 3's strict-end count per size is a new column of that table. Three conditions only (same, same_part, other), as in NH2's size runs.

##### (d) Anything else GPU-only for rows 2 and 3

- **No-context log-probability as "model difficulty":** already stored for every target of every dataset at every size (the `none` row). No run needed. It is an input to the blind analysis only as a comparison (a model-based feature the blind classifier must not use).
- **An embedding from another encoder for the blind classifier:** rejected. Any time-series encoder trained on public corpora (Chronos-2, MOMENT, TiRex) shares training data with Chronos-T5, so its embedding could carry Chronos-corpus familiarity into the "blind" classifier and defeat the control. The blind features must be hand-crafted statistics of the raw values (CPU, notebook).
- **A cheap reference forecaster's log-score per target (seasonal naive, ETS)** as a model-free difficulty feature: CPU, statsforecast, minutes. Not a GPU item.
- **Fine-tuned references, twins, planted canaries:** rows 4, 6, 16–18; out of scope here.

So the GPU's whole contribution to rows 2 and 3 is (a) plus (c), with (b)'s draws job as an optional extra. Everything else is analysis on saved files.

#### 3. Job design

Conventions: CLAUDE.md (jobs get no arguments and no environment; settings via `export` or a config file; prefetch on the workspace; `HF_HUB_OFFLINE=1`; `TORCH_DISABLE_NATIVE_JIT=1`; RunRecord; commit before launching; two jobs in parallel, one GPU each; `--time` as a kill deadline, padded 1.5×; never `wrun shell`; no reservations).

**Code changes (Mac, then `wpush`).**

1. `src/fetch_data.py`: one loader per new dataset writing `data/extra/<name>.parquet` with the existing `write()` helper. GiftEvalPretrain datasets through `_arrow_rows(repo, "<name>/data-00000-of-00001.arrow")` (the helper exists; `kdd2022` needs the 10-minute → hourly mean step `sg_carpark` already does; `largest_2021` and `project_tycho` with a seeded cap of 1,000 series; multivariate rows take the first variable as `favorita_sales` does). Chronos weatherbench and solar through `_chronos(name, path, column, limit, cap)` reading one variable folder with a seeded cap of 2,000 series. `wind_farms_daily` is already in `CATALOGUE` and needs no loader.
2. `src/ts_data.py`: a new dict `NH3_CATALOGUE` appended last to `ALL_DATASETS` (positions of existing entries unchanged, as the file's comments require), with label, group, domain, `H = 0` for pretraining-only members, `cousin` for china_air_quality, a `family` note for the one-score-per-family check.
3. `metadata/model_labels.csv`: one row per new dataset for chronos-t5 with source "Chronos paper Table 3" (members) or "absent from Table 3; GiftEvalPretrain" (non-members), confidence documented or inferred.
4. `jobs/make_nh3_configs.py`: datasets = NH2's 50 + the new ones; `other_of` keeps NH2's partner for every NH2 dataset (so re-scored NH2 datasets reproduce their contexts) and draws partners for the new datasets from another family with a fixed seed; `parts` unchanged; writes `nh3_smoke.json`, `nh3_small_s5.json` (five conditions), `nh3_{mini,base,large}_s5.json` (three conditions), `nh3_small_d10.json` (runs 10, three conditions, all datasets, its own `out`).
5. `src/prefetch.py`: nothing, if all new data goes through `data/extra/` (local Parquet); the Chronos weatherbench and solar folders are read once by the fetcher on the workspace and written to `data/extra/`, so jobs never touch the Hugging Face cache for them.
6. `src/nh2_analysis.py`: a `main nh3` mode reading the new output folders, the two pre-registered AUCs, the strict-end counts with the target bootstrap, and the per-target table. (Analysis code can follow the run; the pre-registration text must precede it.)

**The job script** (`jobs/nh3_small_s5.sh`; the three other sizes differ only in the config name and the header comment; `--time` per the table below):

```sh
### NH3 (docs/nohist-plan.md, NH3): Chronos-T5-small, S5, the NH2 set-up on about 30 new datasets (matched non-members,
### twins, the missing pretraining-only members); the NH2 datasets are skipped if their files exist (resumable).
### Est. 20 min. Output: outputs/nh3_small_s5.
###   wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:45 jobs/nh3_small_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/nh3_small_s5.json uv run python src/measure_nohist.py
```

**The config** (`jobs/nh3_small_s5.json`, written by the generator; shown abridged):

```json
{
  "out": "outputs/nh3_small_s5",
  "models": ["amazon/chronos-t5-small"],
  "target_seeds": [2],
  "n_targets": 1000,
  "runs": 5,
  "batch_size": 256,
  "scale": "independent",
  "own": 0,
  "ctx_len": 512,
  "conditions": ["same", "same_part", "other", "noise", "shuffled"],
  "min_part_contexts": 5,
  "datasets": ["uber_tlc_hourly_2026", "taxi_30min_2026", "...", "weatherbench_hourly", "wind_farms_daily"],
  "parts": {"m4_daily": "category", "...": "..."},
  "other_of": {"uber_tlc_hourly_2026": "bdg2_fox", "...": "..."}
}
```

Only the new datasets go in `datasets` for the size runs (the NH2 outputs stay the record for the old ones; the analysis reads both folders). The draws job lists all datasets with `"runs": 10` and `"out": "outputs/nh3_small_d10"`.

**dtype.** fp32 with `allow_tf32 = False`, as every NH run: the whole set of new runs is about two GPU-hours, so the 2× of bf16 buys nothing and would change near-zero Δ against the NH2 numbers. `batch_size` 256 (128 for large) as before; `measure_nohist.py` uses `batch_size`, not `BATCH_TOKENS`.

**Time limits** (model time × 1.5 plus 10 minutes of loading, rounded):

| job | model time | `--time` | GPU |
|---|---|---|---|
| nh3_smoke (4 new datasets × 4 targets) | 1 min | 0:20 | 0 |
| nh3_small_s5 | 12 min | 0:45 | 0 |
| nh3_mini_s5 | 4 min | 0:30 | 0 (after small) |
| nh3_base_s5 | 26 min | 1:00 | 0 (after mini) |
| nh3_large_s5 | 74 min | 2:00 | 3 |
| nh3_small_d10 (optional, 80 datasets, 10 draws) | 37 min | 1:15 | 3 (after large) |

**Command sequence** (from the repo root on the Mac; `ws` and `wpush` from `~/.zsh_aliases`, see CLAUDE.md; the Coder session must be logged in first: `coder login`, then `wrun login` on the workspace if `wrun gpus` says so; both are browser flows Ronald does himself).

```sh
### 0. fetch the new data locally too (the blind-baseline notebook needs the raw values on the Mac)
uv run python src/fetch_data.py bdg2_bear bdg2_fox ... weatherbench_hourly weatherbench_daily solar_5min
### 1. configs, smoke-test the loaders and the config offline at tiny scale
uv run python jobs/make_nh3_configs.py
HF_HUB_OFFLINE=1 CONFIG=jobs/nh3_smoke.json OUT=/tmp/nh3_smoke uv run python src/measure_nohist.py   # CPU, minutes
### 2. commit (RunRecord records the commit), push code, fetch the data on the workspace
git add -A && git commit -m "NH3: matched non-members and missing members for rows 2–3; configs and loaders"
zsh -ic 'wpush'
ws uv run python src/fetch_data.py bdg2_bear bdg2_fox ... weatherbench_hourly weatherbench_daily solar_5min
### 3. smoke on a GPU, then wait for its terminal status
ws wrun gpus
JOB=$(ws wrun submit --gpus 1 --cpus 8 --mem 32 --time 0:20 jobs/nh3_smoke.sh | sed -n 's/^Job \([0-9]*\) submitted.*/\1/p')
while :; do ST=$(ws wrun status --me 2>/dev/null | awk -v id="$JOB" '$1==id {print $6}')
  case "$ST" in completed|failed|cancelled|timeout|preempted|out_of_memory) break;; esac; sleep 30; done
echo "smoke $JOB: $ST"; ws wrun logs "$JOB" | tail -40
### 4. the two main chains, one per GPU slot (submit the second while the first runs)
ws wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:45 jobs/nh3_small_s5.sh
ws wrun submit --gpus 1 --cpus 8 --mem 64 --time 2:00 jobs/nh3_large_s5.sh
###    when nh3_small_s5 is completed:
ws wrun submit --gpus 1 --cpus 8 --mem 64 --time 0:30 jobs/nh3_mini_s5.sh
ws wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:00 jobs/nh3_base_s5.sh
###    optional, after large:
ws wrun submit --gpus 1 --cpus 8 --mem 64 --time 1:15 jobs/nh3_small_d10.sh
###    poll each as in step 3; a job is a result only when its status is completed and the log ends with "done: N files written"
### 5. pull the outputs (small files are committed; logprobs/ stays git-ignored), then analyse in the notebook
zsh -ic 'wpull'
git add outputs/nh3_* && git commit -m "NH3 outputs: run records, configs, targets"
```

Do not submit the chains in a loop; two pending jobs at a time is enough. Check `ws wrun queue` before the large job if the dashboard shows other users' reservations.

#### 4. Data acquisition plan

**Loaders.** One function per dataset in `src/fetch_data.py`, returning `(item_id, start, values)` rows and writing Parquet + JSON sidecar with source URL, licence and settings; raw files cached under `data/raw_fresh/<name>/` as the existing fetchers do. GiftEvalPretrain Arrow files are read with the existing `_arrow_rows` (stream for the 60 MB ones, plain for the small ones); Chronos Parquet with `_chronos`. The `freq` field comes from the row's `freq` (old GluonTS codes, converted by `_freq`). Multivariate `target` arrays: take variable 0 and record it in the note. Aggregation (kdd2022 10 min, PEMS 5 min kept native: pems08 was scored at 5 min, so keep PEMS04/PEMS_BAY/LOS_LOOP native too, and add an hourly-mean variant of one of them only if the hourly transport match is wanted; the plan prefers native frequencies and matching through the member solar at 5 min).

**Licences** (recorded in each sidecar): BDG-2 MIT; GEFCom load (gfc) competition data, research use; PeMS and LargeST public Caltrans data; metro datasets research releases (SHMETRO/HZMETRO from the Physical-Virtual Collaboration paper, Beijing subway from the same authors); china_air_quality Microsoft Research licence (non-commercial research); subseasonal (Microsoft, MIT); covid_mobility Google terms (research); Project Tycho CC BY 4.0; CDC FluView public domain; WeatherBench ERA5 under the Copernicus licence; Chronos datasets under each source's licence as listed on the Hugging Face card. GiftEvalPretrain's collection licence is Apache-2.0 with per-dataset terms. All fine for a thesis.

**NaN handling.** As NH2: a datapoint is a target only if its first 64 values are all observed and not constant (`usable_target`); contexts may contain NaN (kept as missing tokens); datasets with heavy missingness (favorita: 23%) simply yield fewer targets. Report the usable-target count per new dataset next to its series count.

**The target and context rules** apply unchanged: per series drop the held-out tail (H = 0 for every new dataset: none is in Benchmark I), skip the first 64 values, cut into 512-value pieces, keep pieces of at least 100; a series needs at least 164 values to contribute one datapoint. The 2026 twins at 304 daily values give exactly one datapoint each (≈ 240 values), so their target counts equal their series counts (474, 378, 260): all above the 30-target floor, three above 100. Contexts never come from the target's own datapoint or its neighbours within 512 values; in few-series datasets (usgs 5, kdd_cup_london 13, gfc17 8, oikolab 8) most contexts come from the same series at a distance, which `ctx_same_series` records and the "without own-series contexts" check handles as before.

**Pre-registration lines** (to be written into `docs/nohist-plan.md` as "NH3", before any new score):

- Sets: members 24, non-members about 48, cousins 4, twins 12; listed by name with label source. Datasets below 30 usable targets are dropped before scoring and named; nothing is dropped afterwards.
- Target seed 2, cap 1,000, five context draws (primary), S5, first value left out; the NH2 datasets keep their NH2 contexts and partners; new partners drawn with seed 2026_12_16 from another family.
- Primary (H-NH3): share score AUC member > non-member without twins, one-sided permutation, 100,000 draws. Secondary, declared now: the same with the twelve twins as non-members. Both with the three NH2 confound checks (uniform datasets, one score per family, no own-series contexts), Holm within the family.
- Row 3: members caught at zero non-member false positives and at one, with a 95% bootstrap over targets; the same per size; the per-target table pooled over non-member targets at FPR 1%, 0.1% (5 draws and, if the d10 job ran, 10 draws).
- Row 2 (fitted on the same final set, in the notebook): the blind classifier's leave-one-dataset-out AUC on hand-crafted features, declared feature list (sampling step, length, lag-1 autocorrelation, spectral entropy, seasonality strength, scale, share of zeros, domain), and the residual of share on those features. Decision rule written now: if the blind AUC is within 0.05 of the share AUC on the matched set, the share score is not evidence of memory on Chronos-T5; if the share AUC exceeds the blind AUC by more than 0.10 with non-overlapping bootstrap intervals, the model contributes.
- Prediction, written now: the matched set lowers the share AUC (expected 0.65–0.75), since the non-members that already score near 1 are the matched ones; the twins lower it further; the size ordering (mini < small < base < large) persists.

#### 5. Cost and order

| run | purpose | GPU-hours | wall-clock (2 GPUs) |
|---|---|---|---|
| nh3_smoke | loaders, config, offline run | 0.05 | 5 min |
| nh3_small_s5 | the main new evidence for rows 2 and 3 | 0.3 | 20 min |
| nh3_large_s5 | the sizes table on the new sets | 1.2 | 75 min (parallel to small/mini/base) |
| nh3_mini_s5 + nh3_base_s5 | the sizes table | 0.6 | 35 min |
| nh3_small_d10 (optional) | per-target strict end with 10 draws | 0.7 | 45 min |
| total | | about 2.9 (2.2 without d10) | about 2.5 hours, after the data are fetched |

The GPU time is an afternoon; the data work (about 25 loaders, labels, pre-registration, local fetch, workspace fetch) is one to two days, and the notebook for rows 2 and 3 is one more.

**Order.** (1) Score the twelve already-fetched datasets first, in one small job (`nh3_small_s5` with only those twelve: 5 minutes of GPU, no loader work), because they are matched non-members at zero cost and settle most of row 2's question on their own. (2) While that runs, write the loaders for the GiftEvalPretrain and weatherbench candidates. (3) The full nh3 chain on all sizes. (4) The d10 job last, only if the per-target table is wanted in the thesis.

**One recommendation.** Run step (1) today: a small-model job on the eight twins and three fresh new-source datasets already on disk. It is the cheapest run in this document and the one most likely to change the thesis story, because the twins are the non-members a blind classifier cannot separate from members by frequency, domain or source.
