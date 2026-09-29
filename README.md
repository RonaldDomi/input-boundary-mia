# CoDeC-TS

Contamination detection for time-series models via in-context learning.

Time-series foundation models (Chronos, TimesFM, Moirai and others) are routinely reported as "zero-shot" on standard benchmarks such as ETT, Electricity, Traffic, Weather, M4 and Monash. Much of that data, however, sits in the large public corpora these models are pretrained on, and training-data disclosure is partial and self-reported. If a benchmark leaked into pretraining, its "zero-shot" score measures memorization rather than generalization. There is currently no standard way to check this for time-series models.

CoDeC (Zawalski et al., NVIDIA, arXiv 2510.27055) offers a simple, dataset-level test for text LLMs: prepend an example from the same dataset and measure how the model's confidence on a target sample changes. For unseen data the extra context helps; for data the model has already internalized it adds nothing or disrupts memorized patterns, so confidence drops. The contamination score is the fraction of samples where context lowers confidence. It needs only gray-box access to model outputs, no reference data and no tuning, and it separates seen from unseen datasets with near-perfect dataset-level AUC on models with known training corpora.

This project adapts that idea to time-series models (CoDeC-TS). The two open problems are what an "in-context example" means for a forecaster (a longer history, a different series from the same dataset, an extra channel, or explicit support examples) and what "confidence" means for continuous outputs (the model's native proper scoring rule: log-likelihood where a predictive distribution exists, CRPS or quantile loss otherwise). Time series also bring pitfalls text does not have, such as per-window rescaling that changes when context is concatenated, and generic structure (seasonality, trends) shared across unrelated datasets. The goal is to map where the signal works and where it fails: validation on models whose training data is known, controlled fine-tuning experiments, stress tests on hard cases, and an audit of widely used models on standard benchmarks.

The first step is a reduced reproduction of the original CoDeC on text: Pythia-1.4B on the paper's ten ablation datasets (five from the Pile, five published after its cutoff), targeting the same clean separation between seen and unseen data. That reproduction serves as a verified reference implementation and a regression test before any of the time-series work begins.

## Repo layout

Two folders are kept strictly clean, because everything in them must be trustworthy:

- **`jobs/` holds only jobs that are ready to launch.** One `<name>.sh` per job, optionally with its config `<name>.json`. No drafts, tests, scratch files, logs or results. Each `.sh` starts with a comment: what it does, how long it takes, and the exact `wrun submit` line. Jobs are submitted from the repo root (`wrun submit --gpus 1 --time H:MM jobs/<name>.sh`), so paths inside a job (`src/…`, `outputs/…`) are relative to the root.
- **`outputs/` holds only what jobs wrote.** One subfolder per job or experiment, each with the job's `run-*.json` record (`src/run_record.py`). Nothing is created, edited, renamed or deleted there by hand; notebooks only read it. Numbers in the paper or thesis come from here and nowhere else.


## Reproducing the paper's figures: worth and setup

"Local" means feasible on a 16 GB M4 MacBook Air.

| Figure | What it shows | Worth for this project | Setup | Cost |
|---|---|---|---|---|
| **Fig. 1 / 10** | Per-token confidence change on one gsm8k and one ArXiv example | Done (`notebooks/fig1.ipynb`) | Pythia-1.4B, texts located in gsm8k train and MIMIR ArXiv members | minutes |
| **Fig. 3 + Table 1** | CoDeC vs loss / Min-K% / zlib, seen vs unseen, dataset-level AUC per model | **High.** The core validation; CoDeC-TS needs the same kind of "good graphs" | Pile models: Pythia-410M/1.4B, GPT-Neo-1.3B, RWKV-4-430M (all local). Seen = MIMIR members, unseen = post-2020 datasets. Loss and Min-K% come from the saved no-context pass; zlib needs only the text. Not started (first local attempt removed; findings in `docs/recap-day1.md`). | ~1 h per small model |
| **Fig. 9a/b** | Ablations: context size (1–4 examples; 128–8192 characters) and target dataset size (10–1000) | **High and cheap.** Tells how many samples and contexts are needed, i.e. the compute budget for time series | Pythia-1.4B, the 5 + 5 ablation datasets (App. B.3), 5 runs each. Dataset size can be computed by subsampling saved results; context size needs reruns with 2–4 examples. | minutes (9b) to hours (9a) |
| **Fig. 6** | Fine-tuning on a dataset pushes its score above 90% | **High for the thesis.** The controlled-contamination template needed for time-series models, whose training data is often unknown | Fine-tune a Pythia model for 60 batches on 10 datasets and score after each step. Pythia-160M/410M locally (full fine-tuning of 410M in fp32 is tight on 16 GB; LoRA helps); 1.4B in the cloud | hours |
| **Fig. 4 / 12** | Scores during training (OLMo 7B checkpoints) | **Medium.** A local variant is attractive: Pythia publishes 154 training checkpoints | Load Pythia-410M at `step1000`, `step10000`, … (`revision=` argument) and score seen and unseen datasets | ~1 h per checkpoint set |
| **Fig. 5 / 11** | Per-dataset scores across all Pile models, plus dataset diversity | **Medium.** Mostly a by-product of Fig. 3 with more models | Fig. 3 setup × several models; diversity = spread of sentence embeddings (needs an embedding model) | by-product |
| **Fig. 7 / 13 / 14** | Contamination transfer: fine-tune on MMLU, score related datasets; crops, noise, casing | **Medium.** For time series, whether contamination spreads to related series (ETTh1 → ETTh2 → Electricity) is a real question | Fine-tune Pythia-1.4B on MMLU and its variants; score GPQA, auxiliary QA, gsm8k, Gutenberg | cloud-ish |
| **Fig. 8** | In-context learning behaves like fine-tuning | **Low–medium.** Conceptual support for why CoDeC works, not needed for the port | 0–4 context examples; fine-tuning at 5 learning rates; Pile vs gsm8k | hours |
| **Fig. 15 + Table 2** | Scores on IMO problems before vs after each model's training cutoff | **Low–medium.** The idea is valuable for time series: validation without known training data, using data dated after a cutoff | IMO problems by year; Gemma-3-1B and Llama-3.2-3B fit locally, larger models in the cloud | hours |
| **Table 3** | CoDeC audit of 43 models on 19 benchmarks | **Medium** as a sanity row (Pythia-1.4B); the other models need the cloud | Not started (first local attempt removed; findings on separator, seeds and skip in `docs/recap-day1.md`) | ~1–3 h locally for the Pythia row |
