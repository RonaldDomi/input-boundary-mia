# Chronos-3 membership study: plan and pre-registration

Written 2026-12-18, before any Chronos-3 score, after a five-agent research brief and the swarm review
(`docs/review-icml2027.html`). Committed before the first job; any later change is listed under "Deviations".

## Why

The review's verdict: one model family (Chronos-T5), no validated instrument, intervals at the wrong unit, and a
modality question that only known exposure can answer. Chronos-3 (Amazon, Dec 2026) adds a second, very different
family (encoder-only, patches, group attention, 103 quantiles, no likelihood) whose model card gives the cleanest
member labels yet: a 2025-01-15 training cutoff, every fev-bench and TIME series removed by value matching, GIFT-Eval
test portions excluded, and a list of training sources (`jobs/c3_meta/TRAINING_DATA.md`).

## Decisions

1. **The target includes its own input.** A window = L input values + H future values; only the future is scored,
   given the input. This reopens the closed "no own-history" rule for Chronos-3, on new evidence: on Chronos-T5 a
   planted series is readable with its own past (AUC 0.93 at 64 copies) and almost not without it (0.54; G1b,
   `outputs/g1b_analysis`). A model that only forecasts forward from a given past has no "target alone" anyway.
   The CoDeC-style condition (another series added) stays, as a second row of the same group.
2. **Window sizes.** Sub-daily L = 512, H = 64; daily or coarser L = 60, H = 30.
3. **Raw model, float32, every window its own group.** Never `Chronos3Pipeline.predict` (its batching across series,
   context upsampling, symmetric averaging, integer snapping and clipping change input or forecast).
4. **Common unit.** n(v) = arcsinh((v − loc)/scale) with the window input's mean and std (Chronos-3's InstanceNorm).
5. **Labels** from the model card only (`jobs/c3_meta/chronos3_labels.csv`); every dataset any research report called
   ambiguous stays out of confirmatory tests.
6. **Primary score** S(w) = ℓ_C3(w) − ℓ_Synth(w): Chronos-3's quantile loss minus Chronos-2-Synth's (trained on
   synthetic data only) on the same window, on Synth's 13 levels, in the common unit. Members expected lower.
   It removes window difficulty; Yang et al. 2026 found the reference-calibrated loss the most sensitive detector.
7. **Primary model** chronos-3-large; tiny, mini, small and base form the size sweep.

## Contrasts and confirmatory tests (Holm over T1–T4, one-sided, α = 0.05)

| test | contrast | members | non-members | unit | statistic |
|---|---|---|---|---|---|
| T1 | C2 Quito | Quito-corpus hourly series (in training), 4 matched per benchmark series | QuitoBench hourly, 517 series (not in training) | series | mean S gap (M − N) minus the same gap under Chronos-Bolt-base (released before the corpus); cluster permutation over series |
| T2 | C2 BOOM | matched sibling datasets of the same frequency, type and domain | the 15 BOOM datasets removed through fev-bench | dataset | mean S gap; permutation over datasets |
| T3 | C1 time twins | listed source's Chronos dataset (before the cutoff) | the same source in 2026 | window, clustered by series | S gap minus the placebo gaps (both-member halves, both-non-member halves); exploratory if the placebos fire |
| T4 | C3 GIFT split, electricity | windows ending before the earliest train-split end (rdd) | windows inside the union of test portions | window, paired within series | within-series S difference minus the same difference on the control families (LOOP_SEATTLE, M_DENSE: both sides non-members); sign test over series |

Plus the known-exposure arm:

| test | design | statistic |
|---|---|---|
| P1 | Chronos-3-mini fine-tuned on planted windows at doses 0/1/4/16/64 (coin flip per series inside nine certain non-member datasets; `src/c3_plant.py`) | per dose: AUC of the reference-calibrated loss (planted − base, the exact counterfactual) dose-k vs held-out, mean of per-dataset AUCs; and the readout of every attack, (AUC − 0.5)/(trace AUC − 0.5) |

## Secondary and exploratory

- Pre-registered secondaries: rebuilt log-density and Min-K%++ (`logd`, `z`), the CoDeC continuous Δ (`ctx`), the
  instance rank (`inst_rank`).
- Exploratory: raw native loss, Min-K%, PIT, sharpness / coverage / interval score, input edits (`edit`), roll-out
  drift (`roll`), all other sizes, Chronos-2 and Chronos-2-small, the H4 dataset-level replication (expected to read
  kind), the BOOM kept-10-second boomlets, the GIFT season-matched member windows, solar.

## Controls

- Pre-release models on the same windows: Chronos-Bolt-base (all contrasts), Chronos-2 (Quito only: the corpus was
  released after it).
- Placebos for C1: early vs late halves of the member side (both members), H1 vs H2 of the 2026 side (both
  non-members). Expected AUC 0.5.
- Control families for C3 (both sides non-members).
- Kind control: H4's member vs non-member datasets (expected to separate if a score reads kind).
- Instrument check in P1: the base model on planted vs held-out windows must be at chance.

## Statistics

- Intervals at the inference unit: series (cluster bootstrap) for T1, T3, T4; datasets for T2; 10,000 draws.
- DeLong standard errors next to every AUC; TPR at 1% FPR with cluster-bootstrap intervals.
- Nulls are reported as "not detectable, upper bound X" from the bootstrap, not as "chance".
- Size sweep: paired bootstrap of large − tiny; trend of AUC on log(parameters).

## Predictions written now

- H4 above chance with T1–T4 null: the scores read kind, not membership (the Chronos-T5 result, replicated).
- If T1 or T2 fires but T3 and T4 do not: Chronos-3 knows the source's series, not windows near the cutoff.
- P1: the reference-calibrated trace rises with dose; the readout of the CoDeC Δ and the input edits stays far
  below 1, as on Chronos-T5 (G1).

## Jobs

- `jobs/c3_released.sh`: every contrast × nine models (five Chronos-3 sizes, Chronos-2, Chronos-2-small, Synth,
  Bolt), tier 2 on chronos-3-large, chronos-3-mini and Synth.
- `jobs/c3_plant.sh`: the P1 fine-tune and its scoring.
- `jobs/g12_seeds.sh`: G1 and G2 with two more seeds (review: three seeds).

## Deviations

(none yet)
