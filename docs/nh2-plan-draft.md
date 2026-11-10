# NH2 plan (draft, on hold)

Stashed 2026-11-10 while composite datasets are analysed and discussed with the team. Nothing here has run.
Decisions already taken with Ronald are marked **(decided)**; the rest is my proposal, still open.

## Scoring (decided)
- Scale version **S5 only** (context and target each binned with their own scale).
- **One context in front** of each target (CoDeC's n = 1), repeated with **5 seeds** (5 independent single-context
  draws, Δ averaged per target, then the sign). Do not call these "5 contexts".
- Store all 64 target values; the skip is chosen in the analysis. **Primary: skip the first value**; also report all
  64 and CoDeC's skip-10.
- **~1,000 targets per dataset** (CoDeC Appendix B: "1 000 random samples"), one draw; all usable targets when a
  dataset has fewer. A second draw only adds new contexts for the same targets, so it is not used.
- Purpose: the finished data for presentation (not a confirmation; S5 and the skip were chosen after seeing NH1).

## Datasets (open: depends on the composite analysis)
- All labelled datasets: the 39 of NH1 + the 7 never used (seen: electricity_15min, ushcn_daily, london_smart_meters,
  wiki_daily_100k; unseen: favorita_sales, pems08, boom_hourly). The 2026 collections stay out.
- Composite datasets (M4, KDD Cup 2018, M5, Favorita, Dominick, rideshare, weather, BOOM, FRED-MD, ...) split into
  sub-datasets (e.g. `m4_monthly/Finance`), labels inherited, targets and contexts from the same sub-dataset.
- Open: minimum usable targets per sub-dataset (30, with a sensitivity check without those under 100?).

## Analysis (proposal)
- Primary: share score AUC(seen > unseen), S5, skip 1, one-sided permutation test with labels permuted **per parent
  dataset** (sub-datasets of one parent are not independent); also each parent weighted equally.
- Secondary: all 64 values, skip-10, median Δ per dataset (continuous; the share score is near its ceiling under S5),
  help term (needs the other-dataset context: keep it? roughly doubles compute).
- Sensitivity: without datasets under 100 targets; AUC on the newly added datasets alone.

## E4 with S5 (decided to run; details proposed)
- Base T5-small, copy fine-tuned on group A, copy fine-tuned on group B; the 12 group datasets unsplit (the copies
  were fine-tuned on whole datasets); same scoring as above; D = trained − other checkpoint, exact test over 924 splits.

## Later
- Chronos-T5-large (and tiny/mini/base) with the same setup.

## Steps once resumed
1. Composite table for approval. 2. Pre-registration in docs/nohist-plan.md (NH2). 3. Code: sub-datasets, configurable
targets and conditions, NH2 analysis; commit. 4. Smoke test. 5. Main run + E4 in parallel (est. 2–4 h and ~1 h).
6. Figure 3-style plot, datasets.html, short report.
