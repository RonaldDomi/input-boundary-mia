# NH2 plan (draft for review, 2026-11-12)

> Superseded by the reviewed pre-registration in `docs/nohist-plan.md` (section NH2). Changes after review: global
> contexts primary (matched as secondary), E4 one-sided with a continuous co-primary, confound checks (uniform only,
> one score per source family, no own-series contexts), electricity_15min and london_smart_meters held-out tails, fixed
> other-dataset partners, 4 twins of seen sources added. Kept below as the reviewed draft.

Replaces the stashed draft of 2026-11-10. Nothing here has run yet. Decisions taken with Ronald are marked
**(decided)**; everything else is a proposal to be checked by the reviewers.

## Goal (every decision below must be defensible against it)

Test, correctly, whether CoDeC-style **dataset-level membership inference** works on a time-series foundation model in
CoDeC's own setup (no own past of the target; one other datapoint of the same dataset as context), and whether what it
detects is **training membership** rather than properties of the datasets.

Two questions, two runs:
1. **Main run (NH2-main):** does the S5 share score separate datasets Chronos-T5-small was trained on from those it was
   not, with CoDeC's sample size and with composite datasets handled properly?
2. **E4 run (NH2-E4):** when the *same* datasets are seen by one fine-tuned copy and unseen by another, does the score
   follow training? This is the only test in which dataset properties cannot explain the result.

## What we already know (from NH1, exploratory)

- S5 share score AUC 0.68 (all 64 values) / 0.77 (first value left out) on 16 seen vs 20 unseen named datasets; S1–S4
  about 0.5; E4 tested only S1–S4 (null).
- Composite analysis (outputs/nh1_analysis/composite/report.txt, 2026-11-12): among uniform datasets alone AUC 0.82
  (11 vs 18), so composition does not produce the result; a context from the target's own part hurts less often than one
  from another part (KDD 83% vs 97%, weather 83% vs 97%, M4 weekly 75% vs 83%); seen M4 daily is an outlier (8% hurt).
- S5 and the skip of the first value were chosen after seeing NH1; NH2 is therefore the clean main run, not a
  confirmation on new datasets (except the 7 added ones).

## Scoring (decided)

- Chronos-T5-small; scale version **S5** (context and target each binned with their own scale); context length 512.
- **One datapoint in front** of each target (CoDeC's n = 1), repeated with **5 seeds** (5 independent single-context
  draws); Δ = mean log-prob of the target values with context − without, averaged over the 5 seeds, then its sign.
- All 64 target log-probs stored; the skip is applied in the analysis. **Primary: first value left out.**
- **About 1,000 targets per named dataset** (CoDeC: "1 000 random samples"), one draw, new target seed 2; all usable
  targets when fewer. No second draw.

## Contexts: global and matched (decided: score both)

- **Global** (`same`): another datapoint from anywhere in the named dataset (CoDeC as written; NH1's condition).
- **Matched** (`same_part`): another datapoint from the target's own metadata part. Only for named datasets with a part
  column (inventory 2026-11-12):

  | Named dataset | Part column | Parts |
  |---|---|---|
  | m4_daily, m4_weekly, m4_monthly (seen); m4_quarterly, m4_yearly (siblings) | category | 6 domains |
  | kdd_cup_2018 (seen) | measurement | 6 pollutants |
  | weather (sibling) | subset | 4 quantities |
  | m5 (unseen) | cat_id | 3 product categories |
  | rideshare (seen) | provider_name | Uber, Lyft |

  m4_hourly has one category only; tourism_monthly, fred_md and dominick have no usable part column (global only).
  Rule (fixed): a part is defined by **what is measured or where the series comes from**, never by location or time.
- Same exclusions as NH1: never the target's own datapoint or its direct neighbours. If a target's part has no other
  usable datapoint, its matched experiments are skipped and counted.
- Controls kept for comparability with NH1 (cheap): `other` (a datapoint of another dataset, rescaled; for the help
  term), `noise`, `shuffled`.
- New output columns: the context's series index, start and part, so later analyses need no rebuild.

## Datasets

- NH1's 39 named datasets (16 seen, 20 unseen, 3 siblings: m4_quarterly, m4_yearly, weather).
- Plus 7 never used in NH1, if each has at least 30 usable targets on the workspace: seen electricity_15min,
  ushcn_daily, london_smart_meters, wiki_daily_100k; unseen favorita_sales, pems08, boom_hourly.
- Label check (relatives of seen datasets, tab 1 of docs/composite-datasets.html): electricity_15min is a variant of
  the seen electricity_hourly (both seen: consistent); taxi_1h is the hourly variant of the seen taxi_30min (both seen);
  siblings stay out of the AUC. No unseen dataset is known to be a variant of a seen one; pems08 and traffic come from
  the same traffic-sensor system (PeMS) but both are unseen.

## Analysis (to be pre-registered in docs/nohist-plan.md before the run)

Unit: the **named dataset**. Siblings are reported separately, never in the AUC.

- **Primary:** share-score AUC (seen > unseen), skip 1, with **matched contexts where a part column exists and global
  contexts elsewhere** (option B of the composite note); one-sided label-permutation test, 10,000 permutations, α = 0.05.
- **Pre-declared comparison:** the same with global contexts everywhere (option A, CoDeC as written; NH1's setup).
- **Secondary (descriptive, with p-values, no multiplicity claim):** all 64 values; CoDeC's skip-10; the median Δ per
  dataset as a continuous score; the help term (Δ_same − Δ_other); AUC among uniform datasets only; AUC on the 7 new
  datasets alone; per-part scores for composites; M4 siblings next to the seen M4 frequencies.
- **Sensitivity:** without datasets with fewer than 100 targets.

## E4 with S5 (decided)

- Models: base Chronos-T5-small and the E4 copies fine-tuned 16,000 steps on group A or group B
  (outputs/ts_e4/group_{a,b}/checkpoints/step-16000; fine-tuned on the full series of their group, so every target
  lies in trained data).
- Datasets: NH1-E4's 16 (12 group datasets + 4 seen drift checks). Same scoring as the main run (S5, ~1,000 targets,
  seed 2, 5 seeds, matched contexts for m5).
- **Primary:** per group dataset D = share(trained copy) − share(other copy); statistic = mean D over the 12; exact test
  over the 924 ways to split the 12 datasets into two groups of 6 (as NH1-E4), two-sided.
- Secondary: base vs each copy (does fine-tuning raise the share on its own datasets?); all 64 values; help term.

## Cost

T5-small scores ~1,100–1,500 windows/s (NH1 run records). Main run ≈ 46 datasets × ≤1,000 targets × (1 + 5 × 4–5
conditions) ≈ 0.8–1 million windows ≈ 15–30 min GPU plus data preparation; E4 ≈ 3 models × 16 datasets ×
≤1,000 × ~21 ≈ 1 million windows. Two jobs in parallel, one GPU each, `--time 3:00`.

## Steps

1. Reviewers check this plan against the goal; reconcile; copy the final version into docs/nohist-plan.md as NH2.
2. Code: measure_nohist (target seed and parts config, `same_part`, context series/start/part columns), nh2_analysis.
   Independent code review.
3. Check the 7 added datasets on the workspace (usable targets, labels).
4. Commit, wpush, smoke test (tiny config), check its outputs.
5. Submit both jobs, monitor, check logs and outputs, wpull, analyse, report.

## Later

- Chronos-T5-large (and tiny/mini/base) with the NH2 setup.
- Training-amount note (passes over each dataset), optional desk check.
