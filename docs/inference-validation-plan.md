# Validation by inference only: twins, more models, more data (plan)

Fixed 2026-11-03, before any score of the new models or datasets exists. Background and reasoning:
`archive/validation-without-finetuning.html`. Rules as in earlier plans: every condition reported, nothing chosen after seeing
the separation, changes reported with their reason.

## 1. Score (one per output type)

- **Quantile models** (Chronos-Bolt, TiRex 1.x, TiRex-2, Toto-2.0, TimesFM-2.0/2.5, Chronos-2):
  - Primary: `pre_same_matched`: 384 values of other series of the same dataset in front of the own history (128),
    each piece mapped to the own history's mean and std; scaled quantile loss over the levels 0.1–0.9.
  - Dataset score = share of targets whose loss rises, averaged over 5 runs.
  - Targets: 100 per dataset, target seeds 0 and 1 (`select_targets`, as in Q1/TA4).
  - Secondary: `pre_noise_matched`, `pre_other_matched`, `pre_same` (native).
- **Models that give samples or a mixture** (Moirai): quantiles 0.1–0.9 from 200 samples (seed 0), then exactly as
  above. Exact log-likelihood is stored as secondary.
- Chronos-T5 keeps its E2 score (log-prob based). It is not mixed with quantile models in any test.

Static baselines from the same runs: loss, Min-K% (worst 20% of steps), and loss relative to a reference model where a
twin exists.

## 2. Labels

`metadata/model_labels.csv`: one row per (model, dataset), with the label, the source document (paper table, model
card, corpus listing) and a confidence flag (documented / inferred).
- seen: the dataset (same source) is in the model's documented training data;
- unseen: no documented exposure;
- cousin: same source at another frequency or subset, or the same source in another collection.
- Cousins and inferred labels are excluded from the primary tests and reported separately.

**Fresh data** gets its own labels:
- `fresh-new-source`: a source never in any documented corpus;
- `fresh-seen-source`: a source seen in training, but values from a period after the model's release.

## 3. Tests

**T1, twin, one side unexposed** (Chronos-2 vs Chronos-2-Synth).
- D(d) = score_A(d) − score_B(d).
- Test: D on A-seen datasets > D on A-unseen datasets (one-sided Mann–Whitney; exact permutation of labels).
- Done exploratorily on 2026-11-03 (+0.139 vs −0.012, p = 0.004); repeated as the primary T1 on the extended dataset
  set.

**T2, twin, both sides exposed differently** (TiRex 1.0 = A vs TiRex-1.1-gifteval = B; TiRex-2 fev-bench vs GIFT).
- Primary: mean D on documented A-only datasets minus mean D on all other datasets (exact permutation over datasets).
  For TiRex: A-only = m4_hourly, m4_daily, m4_weekly, m4_monthly, electricity_hourly, electricity_weekly,
  kdd_cup_2018, temperature_rain (TiRex paper Table 5 vs 1.1's removal of GIFT-Eval datasets).
- Secondary: the bidirectional contrast, A-only minus B-only, where B-only = traffic, dominick, nn5_daily, fred_md,
  tourism_monthly, m3_monthly, weather (B-only inferred from "Chronos zero-shot datasets added").
- Predicted direction: A higher on A-only.
- Excluded: solar_1h, taxi_1h, wind_farms (frequency-ambiguous).

**T3, released before/after** (Toto-2.0-2.5B base vs Toto-2.0-2.5B-FT).
- The fine-tune covers almost all of our datasets, so the unexposed control is the fresh-new-source data (§4).
- Test: D on our seen-after-FT datasets > D on fresh-new-source datasets (one-sided Mann–Whitney).

**T4, corpus crossover within a family.** Only same-architecture pairs (lesson of the Chronos-T5 vs Bolt placebo,
2026-11-03): different architectures differ in detector strength.
- Moirai-1.x (LOTSA) vs Moirai variants, and the TiRex family.
- Model: score[m, d] = model + dataset + γ·seen[m, d]; permutation of labels within dataset.

**T5, fresh 2×2** (new source vs seen source, × old vs 2026 period), all quantile models. Predictions:
- fresh-new-source is scored like unseen: the false-positive rate is measured as the share above the median seen score;
- fresh-seen-source is scored like seen (the detector works at the source level).
- Statistic: AUC(fresh-seen-source vs fresh-new-source), per model and pooled within a family.

**Descriptive only:** the Figure 3 per model, with source-cluster bootstrap confidence intervals. No pooled cumulative
headline.

## 4. Data

**Current:** the 34 datasets of `ts_data.CATALOGUE`.

**Additions** (inference only; listed with labels in `model_labels.csv` before scoring):
- favorita_sales, PEMS08 (or PEMS_BAY): seen for TimesFM and LOTSA models, unseen for the Chronos corpus;
- electricity_15min, ushcn_daily, GIFT-Eval solar/H: unseen for LOTSA;
- london_smart_meters, wiki_daily_100k: variety;
- BOOM (Datadog): unseen for almost all models.

**Fresh** (window entirely in the new period; hourly or daily only):
- fresh-new-source: QuitoBench (hour), SG car parks, Energinet 2026, USGS discharge 2026;
- fresh-seen-source: Wikipedia pageviews 2026, ERA5 2026 (Open-Meteo), NYC TLC 2026, Ecobici 2026.

## 5. Jobs
- `jobs/tw1_tirex.sh`: TiRex 1.0 and TiRex-1.1-gifteval, our 34 datasets (T2). No new code.
- New wrappers, each smoke-tested before its job: Toto-2.0 (base, FT), TiRex-2 (four checkpoints), Moirai-1.0/1.1
  (separate environment).
- Dataset additions and fresh-data fetchers: loaders writing `data/extra/*.parquet`; catalogue entries added before
  scoring.
- `jobs/tw2_precision.sh` (added 2026-11-03, before any result): precision replicate. The 5 runnable quantile models
  (Chronos-2, -Synth, Bolt, TiRex, TimesFM-2.5), 300 targets per dataset, a new target seed (2), primary score and its
  two controls. Reported separately from the seed-0/1 results; it does not replace them.
- `jobs/tw3_moirai.sh` (added 2026-11-03, before any Moirai score): Moirai 1.0-R and 1.1-R, three sizes, in
  envs/uni2ts.
  - Patch size fixed per frequency, set to the smallest uni2ts allows (S 64, T 32, H 32, D/W 16, M/Q/Y 8;
    `src/moirai_forecast.py`). uni2ts's "auto" would change with the prefix length.
  - Quantiles from 200 samples (seed 0, drawn per input); exact log-likelihood stored per step.
  - "Shared" scaling is not defined for Moirai; matched and native only.

**Update 2026-11-03, before any TiRex-2 or Toto score.** Wrapper checks showed that `NX-AI/TiRex-2` and
`TiRex-2-fevbench` have identical weights, and that the two gifteval checkpoints run with different settings from
them (context 8192+928, no arcsinh, no trend differencing, sign-flip averaging). Under the twin rule (same architecture
and settings):
- the **TiRex-2 twin is `gifteval-pretrain` (A) vs `gifteval-zs` (B)**; identical configurations, A additionally saw
  GiftEvalPretrain.
  - T2 statistic: mean D on A-only datasets minus all others, exact permutation.
  - A-only (inferred from the paper; to confirm with NX-AI): taxi_30min, uber_tlc_hourly, uber_tlc_daily, rideshare,
    traffic, fred_md, nn5_daily, tourism_monthly, m3_monthly, weather.
  - Predicted A higher.
- fevbench vs the gifteval variants is reported descriptively only, since their settings differ.
- Toto-2.0 base vs FT is scored on the 34 datasets now (TW4); its T3 test waits for the fresh new-source control data.

**Data and labels fixed 2026-11-03, before any score on the new datasets.**
- `src/ts_data.py` gains a `local` source and `EXTRA_CATALOGUE` (16 datasets: 8 additions, 8 fresh). The existing 34
  select identical targets (hash check), and their seeds are unchanged (`ALL_DATASETS` keeps their order).
- Fetchers are in `src/fetch_data.py`. The fresh API window is 2026-01-01 to 2026-10-31.
- QuitoBench and SG Carpark are new sources from an old period (`period_start` None); the other six fresh datasets
  contain only 2026 values.
- `metadata/model_labels.csv` covers 15 models × 50 datasets (473 cells documented, 277 inferred). Flagged judgement
  calls are listed in its `note` column. Primary tests use documented cells only, with inferred cells as sensitivity.
- 2026-11-03: TW3's first run (job 580) sampled each input separately (13 inputs/s on the GPU: about 38 h for six
  models). It was cancelled before any analysis. Its partial outputs (outputs/tw3_moirai) are not used.
  - The wrapper now samples a whole batch on the device, seeded once per batch. On 40 m4_hourly targets, the signs of
    Δ agree 100% with the old per-input version, and the log-likelihoods are identical.
  - Output: outputs/tw3_moirai_v2.
