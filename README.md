# CoDeC-TS

Contamination detection for time-series models via in-context learning.

Time-series foundation models (Chronos, TimesFM, Moirai and others) are routinely reported as "zero-shot" on standard benchmarks such as ETT, Electricity, Traffic, Weather, M4 and Monash. Much of that data, however, sits in the large public corpora these models are pretrained on, and training-data disclosure is partial and self-reported. If a benchmark leaked into pretraining, its "zero-shot" score measures memorization rather than generalization. There is currently no standard way to check this for time-series models.

CoDeC (Zawalski et al., NVIDIA, arXiv 2510.27055) offers a simple, dataset-level test for text LLMs: prepend an example from the same dataset and measure how the model's confidence on a target sample changes. For unseen data the extra context helps; for data the model has already internalized it adds nothing or disrupts memorized patterns, so confidence drops. The contamination score is the fraction of samples where context lowers confidence. It needs only gray-box access to model outputs, no reference data and no tuning, and it separates seen from unseen datasets with near-perfect dataset-level AUC on models with known training corpora.

This project adapts that idea to time-series models (CoDeC-TS). The two open problems are what an "in-context example" means for a forecaster (a longer history, a different series from the same dataset, an extra channel, or explicit support examples) and what "confidence" means for continuous outputs (the model's native proper scoring rule: log-likelihood where a predictive distribution exists, CRPS or quantile loss otherwise). Time series also bring pitfalls text does not have, such as per-window rescaling that changes when context is concatenated, and generic structure (seasonality, trends) shared across unrelated datasets. The goal is to map where the signal works and where it fails: validation on models whose training data is known, controlled fine-tuning experiments, stress tests on hard cases, and an audit of widely used models on standard benchmarks.

The first step is a reduced reproduction of the original CoDeC on text: Pythia-1.4B on nine of the paper's ten ablation datasets (five from the Pile, four published after its cutoff), targeting the same clean separation between seen and unseen data. That reproduction serves as a verified reference implementation and a regression test before any of the time-series work begins.

## Status (2026-11-05)

**Start here: `docs/project-overview.html`** (whole project, results, problems, plan).

Framing is moving from "contamination detection / adapting CoDeC" to **membership inference (MIA) for time-series models**. The overview's wording box explains why; this README's intro and the `.md` plans are still to be updated.

- **Text reproduction done** (Pythia, Fig. 1/3/8a/9): `docs/recap-day1.md` … `recap-day3.md`.
- **Chronos-T5 done** (E1–E6): the signal transfers and is causal, but as a prefix disturbance (ReCaLL-like), not as in-context learning. `docs/t5-findings.html`, `docs/t5-all-results.html`, `docs/recap-day4.md`.
- **Quantile models done** (Q1–Q4: Chronos-2, -Synth, -small, TimesFM-2.5): transfers (AUC 0.75 / 0.77), causal on Chronos-2; CoDeC's help term at chance. `docs/q-findings.html`.
- **TSFMAudit comparison done**: ran their released code on a rebuilt benchmark; inconclusive, neither method beats a blind baseline. `docs/tsfmaudit-comparison.html` (§6 current), `docs/tsfmaudit-plan.md`.
- **Inference-only validation done** (TW1–TW6, `docs/inference-validation-plan.md`): TiRex 1.0 vs 1.1 twin p = 0.0002; Chronos-2 vs Synth twin AUC 0.80; fails on Moirai, TimesFM-2.0, Toto's fine-tune; brand-new sources give false alarms. Analysis: `src/tw6_scores.py`, `src/tw6_tests.py` → `outputs/tw6_analysis/`.

## Repo layout

Two folders are kept strictly clean, because everything in them must be trustworthy:

- **`jobs/` holds only jobs that are ready to launch.** One `<name>.sh` per job, optionally with its config `<name>.json`. No drafts, tests, scratch files, logs or results. Each `.sh` starts with a comment: what it does, how long it takes, and the exact `wrun submit` line. Jobs are submitted from the repo root (`wrun submit --gpus 1 --time H:MM jobs/<name>.sh`), so paths inside a job (`src/…`, `outputs/…`) are relative to the root.
- **`outputs/` holds only what jobs wrote.** One subfolder per job or experiment, each with the job's `run-*.json` record (`src/run_record.py`). Nothing is created, edited, renamed or deleted there by hand; notebooks only read it. Numbers in the paper or thesis come from here and nowhere else.

## Workflow

Every experiment goes through six steps. (1) **Explore** in a notebook on the Mac at tiny scale (e.g. Pythia-70M, a few samples) until the method is right. (2) **Promote** the measurement into `src/measure_<name>.py` (functions plus a `main()` that reads a config and writes inside `RunRecord`); the notebook then imports those functions, so there is one copy of the code. (3) **Smoke-test** the real job on the Mac: `jobs/<name>.sh` with a tiny config (`CONFIG=jobs/<name>.smoke.json sh jobs/<name>.sh`), offline (`HF_HUB_OFFLINE=1`); it must exit cleanly, write the expected files, record `completed`, and skip everything when run a second time. (4) **Ship**: commit, push the code to the workspace, submit the smoke job on a GPU, then the full job, and check the final status, not just "submitted". (5) **Collect** `outputs/` back to the Mac. (6) **Analyze** in `notebooks/<name>.ipynb`, which only reads `../outputs` and never measures.

## Reproducing the paper's figures: worth and setup

"Local" means feasible on a 16 GB M4 MacBook Air. Status as of 2026-10-08: the reproduction is done for Fig. 1, 3, 8a and 9; details in `docs/recap-day3.md`.

| Figure | What it shows | Worth for this project | Setup | Cost |
|---|---|---|---|---|
| **Fig. 1 / 10** | Per-token confidence change on one gsm8k and one ArXiv example | Done (`notebooks/fig1.ipynb`) | Pythia-1.4B, texts located in gsm8k train and MIMIR ArXiv members | minutes |
| **Fig. 3 + Table 1** | CoDeC vs loss / Min-K% / zlib, seen vs unseen, dataset-level AUC per model | **Done for Pythia-410M and 1.4B** (`notebooks/fig3.ipynb`; jobs `fig3.sh` + `fig9.sh`). CoDeC AUC 100% for both, as in the paper; baselines 95 / 90 / 80 vs the paper's ~76 / 78 / 92, explained by our smaller dataset set (`docs/recap-day3.md`) | 5 seen + 4 unseen datasets, 1000 targets, 5 runs, 1-example context. Loss and Min-K% from the no-context pass, zlib from the texts. More models (GPT-Neo, RWKV) or more datasets: ~1 GPU-minute per dataset and model | 7 min (410M) on one GPU |
| **Fig. 9a/b** | Ablations: context size (1–4 examples; 128–8192 characters) and target dataset size (10–1000) | **Done** (`notebooks/fig9.ipynb`, job `fig9.sh`; proof of concept `notebooks/fig9_poc.ipynb`). All claims hold; AUC 100% at every context size | Pythia-1.4B, 5 seen + 4 unseen ablation datasets (App. B.3; the Ukraine page is dropped), 1000 targets, 5 runs, float32. 9b by subsampling the 1-example results | 4.1 h on one GPU |
| **Fig. 6** | Fine-tuning on a dataset pushes its score above 90% | **High for the thesis.** The controlled-contamination template needed for time-series models, whose training data is often unknown | Fine-tune a Pythia model for 60 batches on 10 datasets and score after each step. Pythia-160M/410M locally (full fine-tuning of 410M in fp32 is tight on 16 GB; LoRA helps); 1.4B in the cloud | hours |
| **Fig. 4 / 12** | Scores during training (OLMo 7B checkpoints) | **Medium.** A local variant is attractive: Pythia publishes 154 training checkpoints | Load Pythia-410M at `step1000`, `step10000`, … (`revision=` argument) and score seen and unseen datasets | ~1 h per checkpoint set |
| **Fig. 5 / 11** | Per-dataset scores across all Pile models, plus dataset diversity | **Medium.** Mostly a by-product of Fig. 3 with more models | Fig. 3 setup × several models; diversity = spread of sentence embeddings (needs an embedding model) | by-product |
| **Fig. 7 / 13 / 14** | Contamination transfer: fine-tune on MMLU, score related datasets; crops, noise, casing | **Medium.** For time series, whether contamination spreads to related series (ETTh1 → ETTh2 → Electricity) is a real question | Fine-tune Pythia-1.4B on MMLU and its variants; score GPQA, auxiliary QA, gsm8k, Gutenberg | cloud-ish |
| **Fig. 8** | In-context learning behaves like fine-tuning | **Low–medium.** Conceptual support for why CoDeC works, not needed for the port. **8a done** (`notebooks/fig8a.ipynb` locally; `fig9.ipynb` §7 at 1000 targets): within ~0.02 of the paper | 8a: 0–4 context examples, Pile vs gsm8k (in the Fig. 9 data). 8b: fine-tuning at 5 learning rates, not started | 8a: none extra; 8b: hours |
| **Fig. 15 + Table 2** | Scores on IMO problems before vs after each model's training cutoff | **Low–medium.** The idea is valuable for time series: validation without known training data, using data dated after a cutoff | IMO problems by year; Gemma-3-1B and Llama-3.2-3B fit locally, larger models in the cloud | hours |
| **Table 3** | CoDeC audit of 43 models on 19 benchmarks | **Medium** as a sanity row (Pythia-1.4B); the other models need the cloud | Not started. gsm8k test from the Fig. 9 data: 1.8% vs the paper's 0; separator and skip ruled out as the cause (`docs/recap-day1.md`, `recap-day3.md`) | minutes per benchmark on a GPU |
