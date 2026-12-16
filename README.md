# codec-ts

Master's thesis (Ronald Domi, UZH / ETH Agentic Systems Lab): **membership inference for time-series foundation models**. Context-perturbation attacks (CoDeC, ReCaLL) separate member from non-member datasets almost perfectly on text LLMs; on time-series models the same scores are weaker and harder to trust. The thesis asks why, along two lines: the field's own evaluation standard (blind baselines, same-pool splits, matched references) applied to our time-series results, and the axes on which text and time-series models differ (tokeniser, objective, normalisation, context mechanism, data regime, the data itself).

The project began as an adaptation of CoDeC (Zawalski et al. 2025, arXiv 2510.27055) to time-series models; that work, with a verified reproduction of the paper on Pythia, is the base the current question stands on.

## Start here

- **`docs/presentation.html`** — the talk: the current state of the argument in eight chapters (question, the attack, the standard, time-series results, the exam, the modality, other modalities, verdict) plus an appendix of superseded slides; 67 slides, every borrowed figure sourced. `docs/presentation-old.html` is the 42-slide version from before the restructure of 2026-12-10, kept for comparison. Open in a browser; `#N` jumps to a slide; `P` presents.
- **`docs/knowledge-base.html`** — every paper read, 167 cards in six chapters, with what each means for us.
- `docs/literature-review.html`, `docs/literature-review-2.html` — the two literature passes (why CoDeC is weaker on time series; memorisation as usable information).
- `docs/architecture-transfer.html` — does one time-series model speak for the modality.
- `docs/open-questions.html` — the open list. `docs/compute-unlock-plan.html` — what dedicated GPUs would unlock (a counterfactual Chronos-T5 twin).
- `docs/missing-counterparts.md` — the experiment menu: results that exist on one side (text vs time series, paper vs our runs) and not the other, with what each would take. Read it when planning the next run.
- `docs/checks-plan.md` — the pre-registered plan for the blind baseline and the strict-end checks on the NH2 result (counterparts rows 2, 3, 12), with the three full designs as appendices.
- `docs/STYLE.md` — rules for decks and reports. `CLAUDE.md` — notes for agents: framing, wording, environment, cluster.
- The four story decks (`docs/mia-story.html`, `memorisation-story.html`, `timeseries-story.html`, `information-story.html`) retell knowledge-base chapters 1–4 as slides, one slide per paper with what it did, what it found and what it means for us.

## Results, by experiment

| page | what |
|---|---|
| `results.html`, `examples.html` (repo root) | all scores per target and the worked member example |
| `docs/checks-plan.md` §6b–6d, `notebooks/tpr_low_fpr.ipynb`, `blind_baseline.ipynb`, `instance_recovery.ipynb` | the checks on NH2 (2026-12-16): strict end, matched non-members (`outputs/nh3_twelve_s5`), blind baseline, instance recovery IR1 (`outputs/ir1_small`); products in `data/` and `figures/` |
| `docs/nh2-results.html`, `docs/nh2-sizes.html`, `docs/nohist-plan.md` | NH2: Chronos-T5 without own history, S1–S5 scaling, AUC 0.73–0.82 across sizes; pre-registration |
| `docs/pm1-results.html`, `docs/prefix-mia-plan.md` | PM1: share score vs ReCaLL on 9 models, surrogate test, false alarms on new sources |
| `docs/prefix-jobs-recap.html` | ReCaLL / Con-ReCall prefixes, placebo, prefix swap (jobs 1282–1289) |
| `docs/q-findings.html`, `docs/quantile-plan.md` | Q1–Q4: Chronos-2, -Synth, TimesFM-2.5 |
| `docs/t5-findings.html`, `docs/t5-all-results.html` | E1–E6: Chronos-T5 with own history (the earlier design, kept as record) |
| `docs/finetuning-e4.html` | the E4 fine-tune test and why it looks weaker without own history |
| `docs/project-overview.html` §4–5, `docs/inference-validation-plan.md` | the twin tests (TiRex 1.0 vs 1.1, Chronos-2 vs Synth, placebo) |
| `docs/tsfmaudit-comparison.html` | head-to-head with TSFMAudit's released code |
| `docs/other-models-plan.html` | the design-B pilot for forecasters (next run) |
| `docs/context-perturbation-mia.html` | tutorial: CoDeC, ReCaLL, Con-ReCall in one 2×2 |
| `docs/archive/` | superseded plans, recaps and drafts, with a note on what replaced each |

## Repo layout

- **`jobs/`** holds only jobs ready to launch: one `<name>.sh` per job, optionally `<name>.json`. Each starts with a comment: what it does, how long, the exact `wrun submit` line. Jobs run from the repo root.
- **`outputs/`** holds only what jobs wrote, one folder per job with its `run-*.json` record (`src/run_record.py`). Nothing is edited by hand; notebooks only read it. Numbers for the thesis come from here and nowhere else. Raw `logprobs/` folders are git-ignored.
- `src/` measurement and analysis code; `notebooks/` analysis and exploration (read `../outputs`, never measure); `data/` local caches; `figures/` rendered figures.

## Workflow

(1) Explore in a notebook on the Mac at tiny scale. (2) Promote the measurement into `src/measure_<name>.py` (functions plus a `main()` that reads a config and writes inside `RunRecord`). (3) Smoke-test the job locally with a tiny config, offline. (4) Commit, `wpush`, submit the smoke job on a GPU, then the full job; check the final status. (5) `wpull` the outputs. (6) Analyse in a notebook. Cluster details and sync helpers: `CLAUDE.md`.

## Text reproduction (CoDeC on Pythia)

Done for Fig. 1, 3, 8a and 9 (`notebooks/fig1.ipynb`, `fig3.ipynb`, `fig8a.ipynb`, `fig9.ipynb`; jobs `fig3.sh`, `fig9.sh`). CoDeC AUC 100% on Pythia-410M and 1.4B as in the paper; baselines 95 / 90 / 80 vs the paper's ~76 / 78 / 92, explained by our smaller dataset set. Method conventions that decide whether numbers match (tokenise parts separately, skip the first 10 predictions, separator as an explicit setting, float32) are in `CLAUDE.md`; the day-by-day record is in `docs/archive/recap-day1..4.md`.
