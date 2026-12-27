# scite.ai pass: what the review missed (3 Dec 2026)

Search tool: scite.ai MCP (`search_literature`, `citation_graph`, `get_citation_statements`). Every paper below was checked against `docs/literature-review.html` and `docs/litreview/*.md` (arXiv id and title grep); none of the kept papers is in the review.

How to read the tables:
- **Idea** codes as in the review: A1 forecasting is hard; A2 size; A3 repetition / tokens per parameter; A4 set-up does not carry over; B1 smoothing; B2 model organism; B3 newer models; C gap-relative-to-noise; Fix reference-model calibration; NEW modality shift.
- **Quote**: verbatim text returned by scite. "excerpt" = a full-text passage scite returned (scite does not give the section unless the passage names it). "abstract" = only the abstract was readable. `contentDenied` = scite withheld the full text (licence), so only the abstract was seen.
- Total hit counts are scite's own counts for the query (Boolean queries with more than 3 terms match "most" terms, so big totals are noisy).

---

## Topic 1. MIA / contamination detection on time-series models and TSFMs

Queries:
| Query | Filter | Total hits |
|---|---|---|
| `"membership inference" AND ("time series" OR forecasting)` | 2022+ | 663 |
| `("time series foundation model" OR Chronos OR TimesFM OR Moirai OR "Lag-Llama") AND (contamination OR "training data detection" OR memorization OR "membership inference")` | 2023+ | 1,432 |
| `("data contamination" OR "test set contamination" OR "benchmark leakage") AND ("time series" OR forecasting) AND ("foundation model" OR pretrained)` | 2024+ | 168 |
| `("reference model" OR "difficulty calibration" OR "likelihood ratio") AND ("time series" OR forecasting OR "foundation model") AND ("membership inference" OR contamination)` | 2024+, known TS-MIA papers excluded | 1,680 |
| `citation_graph`, direction "in", seeds TSFMAudit, Yang 2026, Meyer 2025, Johansson 2025, Koren 2024 | depth 1 | 43 citing edges (Meyer 30, TSFMAudit 7, Koren 6, Yang 0, Johansson arXiv 0; Johansson SaTML version 2) |
| `get_citation_statements` on TSFMAudit / Koren / Johansson (SaTML) / Meyer (term "memorization") | | 8 / 6 / 2 / 0 statements |

Citers of the anchors: no paper citing TSFMAudit, Koren, Johansson or Meyer runs a context-perturbation MIA on a TSFM. The TS-relevant citers are listed below (Moghadasi, Chen, Cotton, Yang H.). How citers describe TSFMAudit (verbatim, from Xu et al. 2026, arXiv 2608.23058, section "contamination and leakage"): "TSFMAudit reveals that text-adapted loss detectors are unreliable for time-series models, as low forecast loss often reflects series smoothness or strong generalization rather than memorization [95]."

Kept:
| Reference | DOI | Finding (one line) | Idea | For / against | Quote (verbatim, location) |
|---|---|---|---|---|---|
| Moghadasi, M. N. & Ghaderi, F. (2026). *A Later Test Set Is Not a New Domain: Pretraining Familiarity Survives a Contamination-Free Hold-Out.* arXiv 2609.10357 | 10.48550/arxiv.2609.10357 | On data published after all 13 models, the TSFM advantage follows corpus familiarity (TimesFM on Wikipedia pageviews), not seasonal strength or spectral entropy. | C, Fix, A1 | For "temporal non-members are not clean non-members": a post-cutoff split still carries domain familiarity. Against using predictability features alone to explain gaps. | excerpt: "And the intrinsic explanation fails -neither seasonal strength nor spectral entropy accounts for where the advantage appears." Abstract: "We conclude that a temporal hold-out removes memorisation of a window but not familiarity with a domain" |
| Chen, H., Chen, L., Chen, Y. et al. (2026). *Does Training on Future Data Pay? Look-Ahead Bias in Forecasting with Pretrained Models.* arXiv 2609.20554 | 10.48550/arxiv.2609.20554 | Financial TSFM vintages trained past the forecast origin usually give worse, not better, forecasts (18 of 20 U.S. combinations). | A1, A3 (and Yang 2026) | For "seeing the data does not make TSFM forecasts much better", so loss-based membership signal is small. | abstract (contentDenied): "Temporal exposure therefore establishes an information-set violation, not sufficient evidence of inflated predictive accuracy or investor value." |
| Cotton, P. (2026). *A Stronger Univariate Benchmark for Foundational Time-series Model Evaluation.* SSRN | 10.2139/ssrn.7583618 | A parameter-free online density forecaster beats TimesFM 3.0 on held-out log density by about half a nat on the median FRED series. | A1 | For "TSFM likelihoods are far from the best achievable density", i.e. the noise floor that membership must beat is high. | abstract (no full text indexed): "it beats TimesFM 3.0 on the median series of every stratum by about half a nat" |
| Fracarolli, M., Staniek, M., Riezler, S. (2025). *Embedding-Space Data Augmentation to Prevent Membership Inference Attacks in Clinical Time Series Forecasting.* arXiv 2511.05289 | 10.48550/arxiv.2511.05289 | Retraining TS forecasters with synthetic / augmented samples (ZOO-PCA, MixUp) cuts loss-based MIA success without hurting accuracy. | A3 | For "augmentation and near-copies weaken per-sample membership" in TS. | abstract: "We show that retraining with synthetic data can substantially reduce the effectiveness of loss-based MIAs by reducing the attacker's true-positive to false-positive ratio." |
| Wang, Z., Khatibi, E., Sharma, A. et al. (2026). *Membership Inference Attacks Expose Participation Privacy in ECG Foundation Encoders.* arXiv 2604.10424 | 10.48550/arxiv.2604.10424 | MIA on self-supervised ECG encoders ranges from chance to near perfect; dataset regime (cohort size, diversity) matters more than architecture. | A3, A2 (against), NEW | For "data diversity, not model size, decides leakage" in a TS foundation-style model. | excerpt: "dataset properties (cohort size, redundancy, acquisition homogeneity) can dominate architectural effects" ; "In contrast, leakage attenuates on more diverse datasets" |
| Yang, H. (2026). *Controversies in Zero-Shot Forecasting with Time Series Foundation Models and a Three-Layer Framework for Trustworthy Evaluation.* Computers and Artificial Intelligence 3(6) | 10.70267/cai.v3n6.0120 | Review of 80 TSFM evaluation papers: overlap audits between pretraining corpora and benchmarks are rare. | gap check | Confirms that TS contamination auditing is still thin. | abstract: "In the reviewed literature, empirical audits of overlap between TSFM pretraining corpora and test benchmarks remain limited." |

Flagged but unreadable: Li, Q., Han, X., Wu, J. et al. (2026). *Membership Inference Attack Against Time-Series Prediction Models.* IEEE TDSC 23(2):3464-3476, DOI 10.1109/tdsc.2025.3637371. A journal TS-MIA paper that is not in the review. scite has no abstract or text (contentDenied, `read_fulltext` returned nothing). **Read it from the publisher before the thesis cites it.** Note: the review cites Koren 2024 with the quote "MIA against time-series prediction models, has not yet been properly researched", and this paper may be its journal successor or a separate group. Not checked.

Excluded but close:
- Garza et al. 2026, *Impermanent* (10.48550/arxiv.2603.08707); Wen et al. 2026, *LiveHouse-TS* (10.48550/arxiv.2608.17299); Qiao et al. 2026, *It's TIME* (10.48550/arxiv.2602.12147): live or fresh leakage-free TS benchmarks. They motivate the problem but do not measure membership.
- Shi et al. 2026, *On Unlearning for Time-series Forecasting* (10.48550/arxiv.2610.02865): uses MIA only as an evaluation metric for unlearning.
- Aly et al. 2026, *A Blackbox Access to Load Forecasting Models Is All You Need to Breach Privacy* (10.1145/3856299): property inference, not membership (cites Koren).
- Hoang & Pham 2026, *Better on most days, worse on average* (10.1016/j.finr.2026.100199): release-date control for TSFM volatility forecasts. No abstract readable (contentDenied).
- Kong et al. 2026, *Tracing the Evidence Behind Zero-Shot TS Forecasting* (10.1145/3806096.3844831): 5-page audit taxonomy, no abstract.
- Roy & Roy 2026, *MemGuard-Alpha* (10.48550/arxiv.2603.26797): MIA for LLM-based (text) financial forecasting. No abstract in scite.
- Dai et al. 2026, *Position: Universal TSFMs Rest on a Category Error* (10.48550/arxiv.2602.05287): argues TS is a "container" not a modality. Interesting framing for NEW, but it is a position paper with no memorisation evidence.
- Voyez et al. 2022 (10.5220/0011276100003283) and Gomrokchi et al. 2023 (10.1109/access.2023.3270860): MIA on aggregated TS / RL trajectories. Different setting.

---

## Topic 2. Memorisation in TS models; leakage in TS benchmarks

Queries:
| Query | Filter | Total hits |
|---|---|---|
| `memorization AND ("time series" OR "forecasting") AND (transformer OR "foundation model") AND (training data OR "training set")` | 2023+ | 8,508 (noisy) |
| `("membership inference" OR memorization OR contamination) AND (forecastability OR predictability OR "spectral entropy" OR CRPS OR "quantile loss") AND ("time series")` | 2023+ | 34,185 (noisy) |
| `("time series foundation model" OR Chronos OR Moirai OR TimesFM) AND ("trained from scratch" OR "train from scratch" OR "controlled pretraining") AND (memorization OR "held-out" OR "data repetition" OR "scaling")` | 2024+ | 159 |

Kept:
| Reference | DOI | Finding | Idea | For / against | Quote |
|---|---|---|---|---|---|
| Nagpal, A., Sanyal, D., Mandal, M. (2026). *Mix, Don't Pick: Why Synthetic Corpus Composition Matters for Time Series Foundation Model Pretraining.* arXiv 2606.09912 | 10.48550/arxiv.2606.09912 | Trains Chronos-T5-Mini and Moirai-Small from scratch on 11 synthetic generator families; corpus composition changes error up to 2x. | B2, B3 | For B2: training small TSFMs from scratch is feasible and has a recipe. Does not plant members. | abstract: "across 11 generator families evaluated on Chronos-T5-Mini and Moirai-Small trained from scratch, we find that which generators are useful depends on the model architecture." |

Moghadasi 2026 and Chen 2026 (Topic 1) also belong here. Nothing found on memorisation inside forecasting transformers apart from the papers already in the review (TSFMAudit, Yang 2026, Meyer 2025, Taleb 2026).

Excluded but close:
- Li, Y. et al. 2026, *Loss-Guided Pretraining Data Selection for TSFMs* (10.48550/arxiv.2609.37255): picks pretraining windows by reference-model loss. About curation, not membership. (It does imply that future TSFM corpora may drop very easy and very hard windows.)
- Yu, Maddix, Han 2025, *Implicit Biases of Design Choices for TSFMs* (10.48550/arxiv.2510.19236): patch size, objective and regression to the mean. Possibly useful for A4, but it says nothing about memorisation.

---

## Topic 3. MIA across modalities (the modality shift)

Queries:
| Query | Filter | Total hits |
|---|---|---|
| `"membership inference" AND (modality OR modalities) AND (text OR image OR audio) AND (comparison OR "across modalities")` | 2023+ | 618 |
| `"membership inference" AND ("audio language model" OR speech OR "music generation" OR "audio generation")` | 2023+ | 285 |
| `("membership inference" OR memorization OR "privacy leakage") AND ("tabular foundation model" OR TabPFN OR "in-context learning" tabular)` | 2023+ | 4,593 |
| `(memorization OR "membership inference") AND (tokenization OR quantization OR discretization) AND ("continuous data" OR "numerical" OR "continuous values")` | 2022+ | 18,639 (noisy) |
| `("Extracting training data from diffusion models" OR "diffusion art or digital forgery" OR "understanding and mitigating copy")` | 2023+ | 9 |
| `"membership inference" AND ("diffusion models" OR "image generation") AND (hard OR difficult OR "near chance" OR "fail") AND (pretrained OR "large-scale")` | 2023+ | 276 |

Kept:
| Reference | DOI | Finding | Idea | For / against | Quote |
|---|---|---|---|---|---|
| Wahdany, D., Cresswell, J. C., Guan, N. et al. (2026). *Dataset Inference for Data Provenance and Privacy Auditing in Tabular Foundation Models.* arXiv 2610.24278 | 10.48550/arxiv.2610.24278 | First dataset inference for in-context tabular FMs. Single membership signals are weak; combining signals from input manipulations reaches ROC-AUC up to 0.99. Detectability depends on real vs synthetic pretraining data, not model size. | NEW, A2 (against size), A3, B3 | Closest modality analogue to our set-up (in-context FM, continuous data, dataset level). Against A2. Warns that synthetic-heavy TSFMs (Chronos, Chronos-2) may leak less. | excerpt: "Our ablations indicate that membership leakage is driven less by model capacity, and more by the use of real data in pre-training corpora." ; "real and real-derived synthetic datasets leave strong dataset-level traces, while model size alone has little effect" |
| Capano, F. & Böhler, J. (2026). *Probing Memorization of Tabular In-Context Learning.* arXiv 2606.31208 | 10.48550/arxiv.2606.31208 | With planted members (fine-tuning) and the base model as difficulty reference, tabular ICL memorisation reaches AUC up to 0.67, then mostly vanishes under realistic training (many tasks, random context/query sampling, few epochs). | A3, Fix, B2, NEW | For A3 (random context windows and few epochs dilute memorisation), and a worked example of "planted members + base model as reference". | excerpt: "realistic LTM regimes pre-train on large task mixtures for only 2-5 epochs (Spinaci et al.), which dilutes memorization." ; "The signal is higher for lowcardinality and binary tasks with small training query sizes (Q = 50), but largely vanishes under practical setups (e.g., larger Q = 512, multi-dataset training, random context-query sampling)" |
| Proboszcz, J., Korszun, K., Crisostomi, D. et al. (2025). *Membership and Dataset Inference Attacks on Large Audio Generative Models.* arXiv 2512.09654 | 10.48550/arxiv.2512.09654 | Per-sample MIA on audio generative models (AR codec-token and diffusion) is weak; dataset inference that aggregates many samples works. | NEW, A3 | Same pattern as ours: weak per-sample, usable per-dataset. Supports the CoDeC-style dataset-level framing for a continuous modality. | excerpt, Discussion and Conclusions: "Our study demonstrates that membership inference alone is not a reliable mechanism for verifying whether individual audio samples contributed to the training of large audio generative models. However, when aggregated via dataset inference, the weak per-sample signals accumulate to provide statistically significant evidence of training set inclusion, even with relatively small collections." |
| Dong, J.-K., Lin, Y., Lee, H.-y. et al. (2026). *Membership Inference Attacks against Large Audio Language Models.* arXiv 2603.28378 | 10.48550/arxiv.2603.28378 | A blind baseline on spectral and prosodic features separates train/test speech sets with AUC ≈ 1.0, and standard MIA scores correlate with these artefacts. Memorisation is cross-modal (voice bound to text). | Fix, NEW, gap "blind baseline" | A ready template for a TS blind baseline (spectral features of member vs non-member series). Warns that apparent MIA success in a continuous modality can be pure distribution shift. | abstract (contentDenied): "we demonstrate that common speech datasets exhibit near-perfect train/test separability (AUC ≈ 1.0) even without model inference, and the standard MIA scores strongly correlate with these blind acoustic artifacts (r > 0.7)." |
| Chow, K., Samiullah, O., Sridhar, V. et al. (2025). *Assessing the Effectiveness of Membership Inference on Generative Music.* arXiv 2512.21762 | 10.48550/arxiv.2512.21762 | Existing MIAs mostly fail on MuseGAN; music data looks resilient. | NEW | For "continuous / non-text generative modalities leak less per sample". Small study (one GAN). | abstract: "Similar to prior work on generative audio MIAs, our findings suggest that music data is fairly resilient to known membership inference techniques." |
| Liu, Y., Liu, J., Tan, Y. et al. (2026). *Near-Duplicate Families Break Exact-Record Membership Inference.* arXiv 2609.33909 | 10.48550/arxiv.2609.33909 | With near-duplicates in training, clean-reference MIAs flag non-members as members. Whether the exact record keeps a residual signal depends on the objective: autoregressive LMs keep one, classification does not. | A3, NEW, Fix | Overlapping / re-sampled TS windows and augmented copies are "families". Suggests the training objective (AR token LM vs regression / quantile head) is one axis of the modality shift. | excerpt: "Across nine tested scoring channels, including loss, logit, covariance, and neighborhood statistics, faithful classification families completely erase exact-record separation, whereas autoregressive text models preserve a detectable exact-sequence residual." |
| Carlini, N., Hayes, J., Nasr, M. et al. (2023). *Extracting Training Data from Diffusion Models.* USENIX Security; arXiv 2301.13188 | 10.48550/arxiv.2301.13188 | In a continuous modality, verbatim memorisation needs a new definition, and extraction mostly succeeds on heavily duplicated images. | A3, NEW | For A3 in a continuous modality: memorisation is concentrated in repeated data. (The review cites Carlini's text papers, not this one.) | excerpt: "Because we work with highresolution images, verbatim definitions of memorization are not suitable." ; Figure 5 caption: "Our attack extracts images from Stable Diffusion most often when they have been duplicated at least k = 100 times" |

Excluded but close:
- Ye et al. 2026, *One Framework for All: Cross-Modal MIA for Generative Models* (10.48550/arxiv.2607.04339): only text and image modalities (contentDenied). No comparison of how strong MIA is by modality.
- Liu, Y. et al. 2026, *MIA Against Music Diffusion Models via Generative Manifold Perturbation* (10.48550/arxiv.2602.01645): says "loss-based signals (e.g., reconstruction error) are weakly aligned" in audio. White-box diffusion, so far from our set-up.
- Pêra et al. 2026, two SoKs on tabular MIA (10.48550/arxiv.2601.15874, 10.48550/arxiv.2610.18486): classical tabular models; "general poor performance of these attacks in tabular data". Not foundation models (contentDenied).
- Somepalli et al. 2023, *Diffusion Art or Digital Forgery?* (10.1109/cvpr52729.2023.00586): image replication. Carlini 2023 covers the point.
- Teixeira et al. 2026 ASR auditing (10.1016/j.csl.2025.101812), VoxGuard (10.48550/arxiv.2509.18413), Cai 2026 TTS MIA (10.48550/arxiv.2609.01723), video-LLM MIA (10.48550/arxiv.2604.27002): speech or video MIAs, not screened in depth. None compares modalities.
- Oh et al. 2023, token-level dedup on Korean LMs (10.1109/access.2023.3239668), and Zhang 2025, *Bits for Privacy* (10.48550/arxiv.2512.15335): "quantization" here means weights or text tokens, not value quantisation of continuous data.

---

## Topic 4. ICL in TSFMs; context-based MIA follow-ups; perturbation MIA on continuous data

Queries:
| Query | Filter | Total hits |
|---|---|---|
| `("in-context learning" OR "in-context examples" OR "context length") AND ("time series foundation model" OR Chronos OR TimesFM OR Moirai) AND (forecast OR forecasting)` | 2024+ | 300 |
| `ReCaLL AND ("membership inference" OR "pretraining data detection") AND (prefix OR "non-member prefix" OR context)` | 2024+ | 804 |
| `"membership inference" AND (perturbation OR neighborhood OR "noise injection") AND ("continuous" OR regression OR "time series" OR "sensor")` | 2023+ | 1,374 |
| `"membership inference" AND regression AND ("predictive uncertainty" OR "probabilistic forecast" OR "likelihood" OR "Gaussian")` | 2022+ | 781 |
| `("large language model" OR LLM) AND ("time series" OR "numerical sequences" OR "stock prices") AND (memorization OR memorize OR "training data leakage") AND (forecasting)` | 2024+ | 380 |

Kept:
| Reference | DOI | Finding | Idea | For / against | Quote |
|---|---|---|---|---|---|
| Lu, Z., Chi, H., Baracaldo, N. et al. (2026). *In-Context Probing for Membership Inference in Fine-Tuned Language Models.* NDSS 2026 | 10.14722/ndss.2026.240892 | Context-based MIA explained as an "optimisation gap": members have little loss reduction left, and in-context references simulate a fine-tuning step. | A4, C, Fix | Gives a mechanism for why context perturbation works (members gain less from context). This predicts a weak signal when the model gains little from context in general, which is the TS case. | abstract (contentDenied): "at convergence, member samples exhibit minimal remaining loss-reduction potential, while non-members retain significant potential for further optimization." |
| Michel, T., Basu, D., Kaufmann, E. (2026). *Sequential Membership Inference Attacks.* arXiv 2602.16596 | 10.48550/arxiv.2602.16596 | Theory: on the final model, a single example's membership signal is diluted as training data accumulates. | A3 | For A3 (lots of data per example means little signal), in a theoretical setting. | abstract: "the MI signal vanishes as training data accumulates" |

Wahdany 2026 (Topic 3) is also the main Topic 4 find: a context-manipulation membership test on an in-context foundation model for continuous data. It is tabular, not time series. No paper applies ReCaLL / Con-ReCall / CoDeC-style prefixes to a TSFM.

Excluded but close:
- Asadi et al. 2026, *Align-RAG* (10.48550/arxiv.2608.05571); Zhang et al. 2026, *ECHO* (10.48550/arxiv.2610.16433); Meyer, L. et al. 2026, *t0* (10.48550/arxiv.2609.24559); Yang, L. et al. 2026, *Baguan-TS* (10.48550/arxiv.2603.17439): TSFM in-context / retrieval forecasting. Abstracts not read in depth. Possibly useful for A4 (how much TS context helps), but not about membership.
- Kuditipudi et al. 2025, *Palimpsestic MI* (10.48550/arxiv.2510.19796): "models are more likely to memorize data seen later in training". Text LMs only, but it suggests checking where in training each TS dataset appeared.
- Gao, Jiang, Yan 2025, *Detecting Lookahead Bias in LLM Forecasts* (10.48550/arxiv.2512.23847): applies pretraining-data detection to text prompts, not to series.
- Zafar et al. 2026, *Neighborhood Blending* (10.48550/arxiv.2602.12943); Rita et al. 2026, *Calibrating One-Round MI with Neighbors* (10.48550/arxiv.2609.36331): contentDenied, image classifiers.

---

## Topic 5. Memorisation vs scale / repetition outside text; dataset inference beyond text

Queries:
| Query | Filter | Total hits |
|---|---|---|
| `"dataset inference" AND (images OR audio OR "diffusion" OR "tabular" OR "time series" OR "self-supervised")` | 2023+ | 469 |
| `memorization AND ("model size" OR scale OR duplication OR repetition) AND (protein OR genomic OR DNA OR "speech" OR "audio" OR "music") AND "language model"` | 2023+ | 4,593 (noisy; no useful hit) |

Kept: Wahdany 2026, Proboszcz 2025, Wang 2026 (ECG) and Carlini 2023 (all above). One more:
| Reference | DOI | Finding | Idea | For / against | Quote |
|---|---|---|---|---|---|
| Shi, T., Xiang, C., Xu, Q. et al. (2026). *OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on LLMs.* arXiv 2610.02986 | 10.48550/arxiv.2610.02986 | With members and non-members aligned, the best MIA reaches only AUC 0.68. Curated math data (e.g. GSM8K) is far more detectable than other types. Gains from scale plateau at 32B. No unsupervised MIA is robust to shift. | A2, C, Fix | Against A2 as a general rule (scale helps, then plateaus). For "data type sets detectability", consistent with a modality / data-type effect. Note: our text baseline uses gsm8k, the most detectable type. | excerpt: "curated math data (e.g., GSM8K (Cobbe et al., 2021)) is considerably more detectable than other types. (iii) Overall scores improve from 1B to 13B but plateau at 32B, suggesting that scale alone may not continue to make detection easier." |

---

## Topic 6. Difficulty calibration / reference models under distribution shift

Queries:
| Query | Filter | Total hits |
|---|---|---|
| `("membership inference" OR "pretraining data detection") AND ("distribution shift" OR "temporal shift" OR "blind baseline" OR "post-hoc") AND (members non-members)` | 2024+ | 685 |
| (Topic 1 reference-model query) | | 1,680 |

Kept:
| Reference | DOI | Finding | Idea | For / against | Quote |
|---|---|---|---|---|---|
| Joseph, M. & Hoshen, Y. (2026). *Difficulty Calibration Across Time for Membership Inference in Diffusion Models.* arXiv 2610.40616 | 10.48550/arxiv.2610.40616 | Two calibrations for a continuous modality: an earlier checkpoint as reference (near-perfect), and self-calibration across noise levels using only one model (difficulty persists across levels; membership is localised). | Fix, B1 | A single-model reference idea that could carry over to TS: compare the score at one horizon / context length / smoothing level against neighbouring ones. Untested on TS. | excerpt: "TSC leverages the insight that image difficulty persists across nearby noise levels, whereas the membership signal is highly localized in time." |
| Wang, J., Wang, J., Li, M. et al. (2026). *CheckMIABench: Firm Foundations For Membership Inference Attacks on Language Models.* arXiv 2606.17464 | 10.48550/arxiv.2606.17464 | Builds shift-free MIA testbeds from intermediate checkpoints: data seen before vs after a checkpoint comes from the same distribution. | Fix, B2 | A way to get clean members and non-members for any open TSFM with released checkpoints and a public corpus (e.g. Moirai/LOTSA, if checkpoints exist; not checked). | abstract: "leveraging the insight that training data before and after a fixed point during training are drawn from the same distribution. Therefore, all open-source models with intermediate checkpoints and public training data can be converted into MIA testbeds." |

Dong 2026 (blind baseline, audio) and Moghadasi 2026 (temporal hold-out still carries familiarity) also belong here.

Excluded but close:
- Jebreel et al. 2026, *Revisiting LiRA Under Realistic Assumptions* (10.48550/arxiv.2603.07567): anti-overfitting weakens LiRA. Image classifiers only.
- Yi et al. 2026, *MIA on LLMs in the Wild* (10.48550/arxiv.2601.11314); Zhang et al. 2026, *WildTrace* (10.48550/arxiv.2610.16152): text-only black-box settings.
- Already in the review and not repeated: Zarzecki 2026 (2606.03305), Even 2026 (2602.02819), Yang 2026 score transport (2610.31549), Tong 2025 tokenizer MIA (2510.05699), Chen 2026 window MIA (2601.02751), Chen 2026 diffusion LMs (2601.20125), Taleb 2026 (2603.24213), Pan 2026 electricity TSFM contamination (2607.02623).

---

## Gaps that still look open

Each gap from the review's "Thesis gaps found (nobody has done these)" list, re-checked against this scite pass:

1. **Context-perturbation MIA on any TSFM.** Still open. No citer of TSFMAudit, Koren, Johansson, Meyer or Yang does it, and no search hit applies ReCaLL / Con-ReCall / CoDeC prefixes to a TSFM. Nearest: Wahdany 2026 (input-manipulation dataset inference on in-context *tabular* FMs) and Lu 2026 ICP-MIA (in-context probing, text). Both are good related work and framing.
2. **MIA through cross-series / group attention.** Still open for TS. Wahdany 2026 exploits the "in-context prediction interface" of tabular FMs (other rows as context), which is the closest analogue.
3. **MIA split by series predictability.** Still open. Moghadasi 2026 splits the *forecasting advantage* (not membership) by seasonal strength and spectral entropy, and finds neither explains it. That is a useful negative prior: predictability features may not explain the gap either.
4. **A blind baseline for TS contamination benchmarks.** Still open for TS. Dong 2026 built one for audio (textual, spectral and prosodic features; AUC ≈ 1.0 without the model). It is a direct template.
5. **Training TSFMs from scratch with planted members plus a context-perturbation MIA.** Still open. Pieces exist: Nagpal 2026 trains Chronos-T5-Mini and Moirai-Small from scratch; Capano 2026 plants members in a tabular ICL model and uses the base model as reference; Wahdany 2026 varies corpus composition and model size for tabular FMs.
6. **MIA scored with quantile loss / CRPS, or a density built from quantiles.** Still open. Nothing found.
7. **Why the size trend goes the opposite way in TS and in text.** Still open, but there is new indirect evidence that size is a weak lever outside text: Wahdany 2026 ("model size alone has little effect"), Wang 2026 ECG (dataset regime dominates architecture), OLMo-Detect (text gains plateau at 32B).

New candidate explanation for the modality shift: the evidence points to the **training data regime** (synthetic share, diversity, near-duplicate windows, augmentation, epochs) and the **training objective** (Liu 2026: autoregressive LMs keep an exact-record residual that classification-style objectives lose). Weaker evidence points to modality per se. Two pieces are consistent with this: per-sample membership is weak but dataset-level aggregation works in audio (Proboszcz 2025) and in tabular FMs (Wahdany 2026). Nobody has tested this for time series.
