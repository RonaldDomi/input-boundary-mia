# Information-theoretic view of time series vs text, for memorisation and membership signals

Second literature pass, 3 Dec 2026. Search tool: scite.ai MCP (`search_literature`, `get_citation_statements`, `verify_papers`), plus WebFetch on arxiv.org/abs pages for abstracts scite does not hold. Every kept paper was confirmed to exist with `verify_papers` (29/29 verified, no retractions, no contrasting-evidence flags).

**Why this pass.** The first review (`docs/literature-review.html`, `docs/litreview/*.md`) explained the gap between text and time series (TS) with difficulty, noise, model size and data set-up, but nothing information-theoretic. The trigger was Ravid Shwartz-Ziv's thread: perplexity = bits still needed after the context; H(next) − cross-entropy lower-bounds I(context; next); "bits of what, with respect to what?".

**How to read the quotes.**
- **[abs]** verbatim abstract, from scite's record. **[abs-WF]** abstract read through WebFetch on arxiv.org/abs (a small model passes the text through, so check wording before quoting in the thesis).
- **[excerpt]** verbatim full-text passage returned by scite (scite gives no page; section given when scite names it).
- **[own text via citation record]** a sentence from the paper's own body that scite returned as part of the paper's outgoing citation record (the paper is the *source*, so the words are the paper's own).
- `contentDenied` = scite withheld the full text; only the abstract was seen.
- "Own reasoning" marks inferences that are mine, not the papers'.
- Venues confirmed on a page I read: LLMTime (NeurIPS 2023), Kowalczuk (ICML 2025), Serrà (ICLR 2020), Ethayarajh (ICML 2022), Lu (Findings EMNLP 2023), and the journal papers (Bialek, Lin & Tegmark, Takahashi). All other venues (Delétang ICLR 2024, Theis ICLR 2016, Xu ICLR 2020, Schirrmeister / Zhang / Tan NeurIPS, Harutyunyan ICML 2020, Chronos TMLR) are from general knowledge: check before citing.

---

## 0. The idea in plain words (read this first)

**CoDeC's Δ is a number of bits.** For a target y, own history h and a foreign sample c from the same dataset:

  Δ = log p(y | c, h) − log p(y | h)

With log base 2 this is "how many bits the foreign sample saves when coding the target". Averaged over many targets it is an estimate of the information the model can *use* from c about y. The literature has a name for exactly this: **pointwise V-usable information** (Ethayarajh et al. 2022), and its in-context version (Lu et al. 2023). "V-usable" = information *this model* can extract, which can be far below Shannon mutual information (Xu et al. 2020; Finzi et al. 2026's "epiplexity" is the same idea for learnable structure).

That gives a clean way to ask why CoDeC is weaker on TS. The membership signal is the *difference* in Δ between members and non-members. It can only be large if:

1. **Room:** a foreign sample of the dataset can, in principle, tell the model many bits about the target (the help term for non-members).
2. **Usability:** the model can actually extract those bits in context.
3. **Signal vs noise:** these bits are not swamped by bits that are equal for members and non-members (quantisation, measurement noise, local smoothness).
4. **Bookkeeping:** the way values are turned into tokens does not itself add bits that depend on the prefix (Chronos's scale).

The literature below gives reasons to expect each of these to be worse for Chronos-T5 on TS than for an LLM on text:

- **Room (1).** For processes with a finite number of parameters, the information the past gives about the future grows only like (k/2)·log T (Bialek et al. 2001). Natural text has power-law long-range information (Lin & Tegmark 2017; Takahashi & Tanaka-Ishii 2018). Once the target's own 512-step history has identified "which process is this" (Butera et al. 2026), a foreign series of the same dataset has little left to add. Our own outputs agree: with same-dataset context, non-member Δ on Chronos-T5-large is −0.007 nats per step (≈ −0.01 bits), i.e. no help term at all (`docs/recall-vs-codec.html` §7).
- **Signal vs noise (3).** In likelihood models of continuous data (images), the log-likelihood is dominated by low-level local statistics shared across datasets, and the "semantic" differences that matter are a small fraction of the bits (Schirrmeister et al. 2020; Zhang et al. 2021; Serrà et al. 2020). Chronos quantises with bins 0.0073 wide in scaled units (repo notebook `ts_intro.ipynb`), so every value carries several bits of measurement noise that no model can remove and that are the same for members and non-members.
- **Bookkeeping (4), own derivation.** A token probability equals density × bin width. Chronos's bin width in original units is 0.0073 × scale, and a prefix changes the scale. So log p(token) changes by log(s_with / s_without) per value *even if the forecast density is identical*. This is a membership-independent term inside Δ, and it could explain why only "each part scaled by its own mean" separates members (that variant sets the term to zero). The discrete→continuous conversion behind this is standard (Theis et al. 2016; Gruver et al. 2023, LLMTime).
- **Tokenisation itself is not the culprit.** Discrete-token autoregressive image models leak membership far *more* than diffusion models (Kowalczuk et al. 2025). So "turning numbers into tokens" does not by itself kill the signal; what is in the tokens matters.

---

## 1. Queries and hit counts

`total` is scite's own count. Queries with more than three terms match "most" terms, so large totals are noisy; I screened the top 5–12 hits of each with `fields: [doi, title, year, tally]`.

| # | Query (filters) | Total | Kept |
|---|---|---|---|
| Q1 | `"Chronos" "language of time series" tokenization` | 695,090 | Chronos (context only) |
| Q2 | `"large language models are zero-shot time series forecasters"` | 3 | LLMTime |
| Q3 | `"language modeling is compression"` | 162 | Delétang 2024 |
| Q4 | `membership inference across modalities text image audio comparison` | 2,700,950 | audio MIA/DI, music MIA (both already in first review) |
| Q5 | `time series compression "large language models" arithmetic coding lossless` (≥2023) | 9,740,110 | 0 |
| Q6 | `forecastability "spectral entropy" OR "permutation entropy" …` | 57,291,563 | 0 (1 close) |
| Q7 | `"Forecastable Component Analysis"` | 23 | ForeCA (already in first review) |
| Q8 | `time series tokenization quantization foundation model discretization bins vocabulary` (≥2024) | 194,154 | 0 |
| Q9 | `"How much do language models memorize"` | 2 | Morris 2025 |
| Q10 | `"usable information" computational constraints V-information` | 49,128,183 | Xu 2020 |
| Q11 | `epiplexity` | 83 | Finzi 2026 |
| Q12 | `"Predictability, complexity, and learning"` | 14 | Bialek 2001 |
| Q13 | `"Understanding dataset difficulty" "V-usable information"` | 33 | Ethayarajh 2022; Lu 2023 |
| Q14 | `time series foundation model in-context learning examples from related series improves forecast` (≥2024) | 2,250,912 | 0 (1 close) |
| Q15 | `"mutual information" past future time series predictive information estimation forecasting limit` | 64,385,954 | Catt 2026 |
| Q16 | `"Privacy attacks on image autoregressive models"` | 3 | Kowalczuk 2025 |
| Q17 | `membership inference speech tokens OR "speech language model" OR "audio tokenizer" memorization` (≥2023) | 2,050,822 | 0 |
| Q18 | `membership inference regression models continuous outputs versus classification` | 5,590,857 | Tan 2022 |
| Q19 | `mixup memorization membership inference data augmentation privacy` | 163,500 | 0 new |
| Q20 | `quantization noise uniform binning entropy "differential entropy" discretization likelihood continuous data bits per dimension` | 562,004 | 0 (led to Q22) |
| Q21 | Serrà et al. title | 6 | Serrà 2020 |
| Q22 | `"A note on the evaluation of generative models"` | 5 | Theis 2016 |
| Q23 | `"Do deep generative models know what they don't know"` | 2 | 0 (close) |
| Q24 | `likelihood dominated by local pixel correlations low-level statistics hierarchy of distributions anomaly detection invertible networks` | 3,083,679 | Schirrmeister 2020; Zhang 2021 |
| Q25 | `"Information-Theoretic Membership Inference for Granular Quantification of Memorization"` | 0 | – (paper cited in first review not indexed) |
| Q26 | `membership inference information-theoretic bound mutual information training data model "bits"` (≥2022) | 18,569,285 | 0 (InfoRMIA found via Q19 list, close) |
| Q27 | `lossless compression time series pretrained transformer foundation model arithmetic coding sensor data` (≥2023) | 362,985 | 0 |
| Q28 | `compression-based membership inference OR "dataset inference" compression ratio non-text data images` (≥2022) | 20,320,390 | 0 new |
| Q29 | `"locality and globality" forecasting groups of time series` | 106,019,526 | 0 (Montero-Manso, contentDenied) |
| Q30 | `time series foundation model context length scaling forecast accuracy longer context information` (≥2024) | 1,577,941 | Butera 2026 |
| Q31 | `Hilberg law power-law mutual information natural language entropy rate neural language models` | 3,329,695 | Takahashi 2018 |
| Q32 | `"Critical behavior in physics and probabilistic formal languages"` | 2 | Lin & Tegmark 2017 |
| Q33 | `information bottleneck memorization training data "information in weights" generalization` | 61,724,559 | Harutyunyan 2020 |
| Q34 | `mixup augmentation membership inference privacy leakage regularization effect` (≥2020) | 313,339 | Farokhi 2020 |
| Q35 | `time series tokenizer information loss quantization error vocabulary size ablation forecasting language model` (≥2024) | 531,670 | 0 |
| Q36 | `"in-context" compression rate numerical sequences language model bits per value time series arithmetic coding` (≥2023) | 3,334,119 | 0 |
| Q37 | `membership inference time series forecasting models vulnerability seasonality trend` (≥2023) | 649,890 | 0 |
| Q38 | `language model memorized time series datasets contamination LLM forecasting numerical memorization` (≥2024) | 207,237 | 0 new |
| Q39 | `rate-distortion "information bottleneck" time series forecasting predictive information compression representation` | 61,926,301 | 0 |
| C1 | citation statements of Delétang 2024 with term "time series" / "membership" | 0 / 0 | – |
| C2 | citation statements of Morris 2025 with term "membership" | 3 | used as context |

**Gaps (searched, nothing found):** no paper measures LLM or TSFM compression rates *on time series* in scite's index (Q5, Q27, Q36); no paper compares membership signals across modalities and explains the difference with entropy, redundancy or tokenisation (Q4, Q17, Q26); no paper studies MIA vs quantisation resolution of the *input* (Q8, Q20, Q35).

---

## 2. Kept papers by topic

Columns: Reference · ID · Finding (one line) · Quote [type, location] · Bite for the thesis.

### Topic 1: tokenisation and quantisation of continuous values as lossy coding

| Reference | ID | Finding | Quote | Bite |
|---|---|---|---|---|
| Ansari et al. 2024, *Chronos: Learning the Language of Time Series*, TMLR | arXiv 2403.07815 | Chronos = scaling + uniform quantisation into a fixed vocabulary + cross-entropy. The tokenizer is a lossy coder with a scale-dependent step. | "Chronos tokenizes time series values using scaling and quantization into a fixed vocabulary and trains existing transformer-based language model architectures on these tokenized time series via the cross-entropy loss." [abs-WF] | Everything below assumes this coder. Bin width 0.0073 scaled units = 0.0073 × scale in original units (repo `notebooks/ts_intro.ipynb`). |
| Gruver, Finzi, Qiu, Wilson 2023, *Large Language Models Are Zero-Shot Time Series Forecasters* (LLMTime), NeurIPS | arXiv 2310.07820; 10.52202/075280-0861 | Digit tokenisation; gives a procedure to turn discrete token probabilities into continuous densities, so likelihoods of TS models can be compared across tokenisers. | "we propose procedures for effectively tokenizing time series data and converting discrete distributions over tokens into highly flexible densities over continuous values." [abs-WF] | **Jacobian correction for Δ:** convert Chronos token log-probs to log-density in original units (subtract log of bin width × scale). Then a prefix that changes the scale no longer shifts Δ by bookkeeping alone. |
| Theis, van den Oord, Bethge 2016, *A note on the evaluation of generative models*, ICLR | arXiv 1511.01844 | Log-likelihood on discretised data = code length in bits; continuous densities must be related to it through the discretisation. | "The negative of this log-likelihood is equivalent to the average number of bits (assuming base-2 logarithm) required to losslessly compress the discrete data with an entropy coding scheme optimized for Q" [own text via citation record, §"log-likelihood"] | Same Jacobian bite; also justifies reporting all Δ in **bits per value**, the unit that is comparable to bits per text token. |
| Kowalczuk, Dubiński, Boenisch et al. 2025, *Privacy Attacks on Image AutoRegressive Models*, ICML | arXiv 2502.02514 | Discrete-token image AR models leak far more membership than diffusion models of similar quality; DI needs 4 samples vs 200. | "achieves a remarkably high success rate in detecting training images (with True Positive Rate at False Positive Rate = 1% of 94.57% vs. 6.38% for DMs with comparable attacks)" / "it requires as few as 4 samples to detect dataset membership (compared to 200 for DI in DMs)" [abs-WF] | Counter-evidence to "tokenising continuous data kills MIA". The thesis should not blame tokenisation per se, but what the tokens encode (noise share, scale). Cheap check already possible: Chronos (discrete) vs Moirai (continuous) on the same CoDeC set-up (`outputs/pm1_moirai` exists). |
| Proboszcz, Korszun, Crisostomi 2025, *Membership and Dataset Inference Attacks on Large Audio Generative Models* | arXiv 2512.09654 | Per-sample MIA on audio codec-token models is weak; dataset inference works. **Already in first review.** | "the per-sample membership signal is weak for models trained on large and diverse datasets" [abs] ; "audio autoregressive models also operate on discrete token sequences … the same LLM-derived MIAs are directly applicable" [excerpt] | Closest cross-modality analogue (codec tokens of a continuous signal). Same pattern as ours: weak per-sample, OK at dataset level. |

### Topic 2: entropy rate, predictability and noise floors

| Reference | ID | Finding | Quote | Bite |
|---|---|---|---|---|
| Bialek, Nemenman, Tishby 2001, *Predictability, Complexity, and Learning*, Neural Computation 13(11) | 10.1162/089976601753195969 | Predictive information I(past; future) can stay finite, grow like log T (finite-parameter processes, coefficient = number of parameters / 2), or grow as a power law (nonparametric). | "If the time series allows us to learn a model with a finite number of parameters, then I(pred)(T) grows logarithmically with a coefficient that counts the dimensionality of the model space." [abs] ; "this reduction in entropy is Shannon's definition of the information that the past provides about the future" [excerpt] | **Upper bound on CoDeC's help term.** If a dataset is roughly a k-parameter process, a foreign series of length T_c after own history T_h can add at most ≈ (k/2)·log2((T_h+T_c)/T_h) bits about the shared parameters. For k = 10, T_h = T_c = 512 → ≈ 5 bits *per series*, i.e. < 0.1 bit per target value. Compare with what Δ measures. |
| Lin & Tegmark 2017, *Critical Behavior in Physics and Probabilistic Formal Languages*, Entropy 19(7):299 | 10.3390/e19070299 | Mutual information between symbols decays exponentially for regular/Markov processes but as a power law in natural language, music and DNA. | "All measured curves are seen to decay roughly as power laws, explaining why they cannot be accurately modeled as Markov processes, for which the mutual information instead plummets exponentially" [own text via citation record, Introduction] | **Cheap model-free contrast:** estimate token-token MI vs distance on Chronos-tokenised TS and on Pythia-tokenised text. If TS decays exponentially and text as a power law, a distant (foreign) prefix has much less to offer in TS. CPU only. |
| Takahashi & Tanaka-Ishii 2018, *Cross Entropy of Neural Language Models at Infinity*, Entropy 20(11):839 | 10.3390/e20110839 | Cross-entropy of neural LMs falls as a power law in context length (and data size) with a positive floor; English ≈ 1.12 bits per character at infinity. | "the effects of the two parameters, the training data size and context length, on the cross entropy consistently obey a power-law decay with a positive constant" [abs] | **Context-gain curve:** measure Chronos's per-value cross-entropy vs context length (16…512, and with a foreign prefix in front). Fit power law vs log saturation, and do the same on Pythia text. Predicts where CoDeC has room. |
| Catt 2026, *The Knowable Future: Mapping the Decay of Past-Future Mutual Information Across Forecast Horizons*, SSRN | 10.2139/ssrn.6105526 | Auto-mutual information at lag h (kNN estimator) predicts realised forecast error on 1,350 M4 series; association is frequency-dependent. | "We operationalise forecastability as auto-mutual information (AMI) at lag h, measuring the reduction in uncertainty about future values provided by the past." [abs] | Use the same kNN-MI estimator *across* series: I(series_i; series_j) within a dataset = model-free ceiling on what a foreign prefix can tell. Stratify CoDeC AUC by it. |
| Goerg 2012, *Forecastable Component Analysis (ForeCA)* | arXiv 1205.4591 | Forecastability Ω from spectral entropy; separates forecastable signal from white noise. **Already in first review** (as Goerg 2013). | "separate a multivariate time series into a forecastable and an orthogonal white noise space" [abs] | Ω gives a per-series "structure share"; see bite B6. |
| Serrà et al. 2020, *Input complexity and out-of-distribution detection with likelihood-based generative models*, ICLR | arXiv 1909.11480 | Likelihoods of generative models are dominated by input complexity; subtracting a compressor's code length (a likelihood ratio) fixes OOD detection. | "we pose that this problem is due to the excessive influence that input complexity has in generative models' likelihoods … use an estimate of input complexity to derive an efficient and parameter-free OOD score, which can be seen as a likelihood-ratio" [abs-WF] | The image analogue of zlib-MIA. For TS: normalise Δ or loss by a TS compressor's bits per value (e.g. bits under a fitted AR model or a lossless float compressor). Overlaps with first review's zlib / reference-model discussion. |
| Schirrmeister, Zhou, Ball, Zhang 2020, *Understanding Anomaly Detection with Deep Invertible Networks through Hierarchies of Distributions and Features*, NeurIPS | arXiv 2006.10848 | Low-level features common to all natural images dominate the likelihood; high-level differences need a likelihood ratio against a general model, or only the last (coarse) scale. | "Convolutional networks learn similar low-level feature distributions when trained on any natural image dataset and these low-level features dominate the likelihood." [abs] | **Local vs global split for TS:** bits explained by a *local* predictor (Chronos with only the last 16–32 values, or an AR(p)) are shared by members and non-members; compute Δ on the residual "global" bits only. |
| Zhang, Zhang, McDonagh 2021, *On the Out-of-distribution Generalization of Probabilistic Image Modelling*, NeurIPS | arXiv 2109.02639 | Likelihood generalisation of image models is dominated by local features; a purely local autoregressive model compresses and generalises almost as well. | "in the case of image models, the OOD generalization ability is dominated by local features" [abs] | Same as above; supports measuring how many of Chronos's bits a short-context model already explains. |

### Topic 3: models as compressors; memorisation measured in bits

| Reference | ID | Finding | Quote | Bite |
|---|---|---|---|---|
| Delétang, Ruoss, Duquenne et al. 2024, *Language Modeling Is Compression*, ICLR | arXiv 2309.10668 | Predictors are compressors; a text-trained LLM compresses image patches and audio better than PNG/FLAC; the compression view explains in-context learning and tokenisation. | "Chinchilla 70B, while trained primarily on text, compresses ImageNet patches to 43.4% and LibriSpeech samples to 16.4% of their raw size, beating domain-specific compressors like PNG (58.5%) or FLAC (30.3%)" [abs-WF] | **Report Chronos as a compressor:** bits per value on member vs non-member datasets, with and without context (Δ = saved bits). Text CoDeC numbers in the same unit from `outputs/fig3`, `outputs/fig9` (Pythia). No scite-indexed paper does this for TSFMs (C1 = 0 hits). |
| Morris, Sitawarin, Guo et al. 2025, *How much do language models memorize?* | arXiv 2505.24832 | Splits memorisation into unintended memorisation (bits about this dataset) and generalisation (bits about the process); GPT-style capacity ≈ 3.6 bits/parameter; scaling laws link capacity and data size to MIA. | "We formally separate memorization into two components: unintended memorization, the information a model contains about a specific dataset, and generalization, the information a model contains about the true data-generation process" / "approximately 3.6 bits per parameter" [abs-WF] | **Capacity budget:** Chronos-T5-Large 710M × 3.6 ≈ 2.6 Gbit vs bits in its training data (≈84B observations × bits/value). Same for Pythia-410M (≈1.5 Gbit vs 300B tokens × bits/token). Own arithmetic suggests *both* are far over capacity, so capacity alone does not explain the gap; what differs is *which* bits are kept (structure vs noise). |
| Finzi, Qiu, Jiang et al. 2026, *From Entropy to Epiplexity* | arXiv 2601.03220 | Splits information into epiplexity (structure a bounded learner can extract) and time-bounded entropy (unpredictable content, e.g. chaos, pseudorandomness). | "Epiplexity captures the structural content in data while excluding time-bounded entropy, the random unpredictable content exemplified by pseudorandom number generators and chaotic dynamical systems." [abs] | **"Bits of what?" answered for TS:** per dataset, estimate structure bits (loss of a weak model − loss of Chronos-large) vs noise bits (loss of Chronos-large). Predict CoDeC separability from the structure share. Our `alone_*` runs (mini…large) give this for free. |
| Xu, Zhao, Song, Stewart, Ermon 2020, *A Theory of Usable Information Under Computational Constraints*, ICLR | arXiv 2002.10689 | V-information: information a given model family can use; can be created by computation and estimated with guarantees. | "Unlike Shannon's mutual information and in violation of the data processing inequality, V-information can be created through computation." [abs] | Formal name for what Δ measures: usable, not Shannon, information. A foreign series may share many Shannon bits with the target that Chronos-T5 cannot use (it was trained on single series). |
| Ethayarajh, Choi, Swayamdipta 2022, *Understanding Dataset Difficulty with V-Usable Information*, ICML (Outstanding Paper) | arXiv 2110.08420 | Pointwise V-information (PVI) = per-instance usable information; lets one compare datasets for a fixed model. | "we frame dataset difficulty -- w.r.t. a model V -- as the lack of V-usable information … We further introduce pointwise V-information (PVI) for measuring the difficulty of individual instances" [abs-WF] | **CoDeC Δ = PVI of the context about the target.** Writing it this way gives the thesis a principled unit and a dataset-level reading (mean PVI = usable information of "another sample of this dataset"). |
| Lu, Chen, Li et al. 2023, *Measuring Pointwise V-Usable Information In-Context-ly*, Findings of EMNLP | arXiv 2310.12300 | PVI can be estimated with in-context exemplars, no fine-tuning; estimates are stable across exemplar choice and shot count. | "in-context PVI estimates remain consistent across different exemplar selections and numbers of shots" [abs-WF] | Closest existing formulation of CoDeC's quantity (in text). Not membership-related. For TS: check whether Δ is equally stable across context draws (we store 5 draws). |

### Topic 4: information gain from context; shared vs series-specific information

| Reference | ID | Finding | Quote | Bite |
|---|---|---|---|---|
| Butera, De Felice, Cini et al. 2026, *Why Do Time Series Models Need Long Context Windows?* | arXiv 2606.01999 | Forecasting a group of series = (i) identify the generating process, (ii) forecast given it. Long windows mostly reduce uncertainty about *which* process; foundation models need longer windows for this than models trained on the target domain. | "they reduce the uncertainty about which specific process is generating the input time series during operation" [abs] ; "the input sequence length required to resolve uncertainty about the target process will still depend on the pretraining distribution" [own text via citation record, §"the cost of GPI in foundation models"] | **Shrink the own history.** CoDeC's foreign prefix can only help with process identification that the own history has not done yet. With 512 own steps, little is left; with 32–64 own steps, a same-dataset prefix should help non-members more and the member/non-member gap may grow. One GPU job. |
| Bialek et al. 2001 (above) | | Same: information about shared parameters saturates logarithmically. | | Gives the expected shape of Δ vs prefix length. |
| Catt 2026 (above) | | MI between past and future of one series. | | Extend to MI between two series of one dataset (ceiling for the help term). |

### Topic 5: augmentation, regularisation and information in the weights

The first review covers TSMixup, KernelSynth and augmentation vs MIA (Kaya & Dumitras 2021, Chronos §4.1, Choquette-Choo 2021). Here only the information-theoretic additions.

| Reference | ID | Finding | Quote | Bite |
|---|---|---|---|---|
| Farokhi & Kâafar 2020, *Modelling and Quantifying Membership Information Leakage in Machine Learning* | arXiv 2001.10648 | Membership leakage as conditional mutual information; it decreases with training-set size and regularisation, increases with model sensitivity. | "We show that the mutual information leakage is a decreasing function of the training dataset size and the regularization weight." [abs] | Mixup and dataset-uniform sampling act as regularisation and enlarge the effective dataset; predicts lower leakage, matching weaker loss MIAs. Theory only. |
| Harutyunyan, Reing, Ver Steeg, Galstyan 2020, *Improving Generalization by Controlling Label-Noise Information in Neural Network Weights*, ICML | arXiv 2002.07933 | Memorisation = Shannon information in the weights about the training labels given inputs, I(w : y \| x); augmentation "sometimes help[s], but do[es] not prevent" it. | "the amount of memorized information can be quantified with the Shannon mutual information between weights and the vector of all training labels given inputs, I(w : y \| x)" [abs] | Frames the TS question as: how many bits of each series' *noise* did Chronos store? The noise bits are what membership tests rely on; mixing two series halves the per-series noise bits that reach the weights (own reasoning). |
| Tan, Mason, Javadi, Baraniuk 2022, *Parameters or Privacy: A Provable Tradeoff Between Overparameterization and Membership Inference*, NeurIPS | arXiv 2202.01243 | Optimal MIA on (over-parameterised) linear regression with Gaussian data; vulnerability rises with parameters; also shown for time-series regression with Fourier features. | "increasing the number of model parameters renders them more vulnerable to membership inference attacks" / "time-series regression using Fourier components" [excerpt, Conclusions] | Gives a closed-form toy where noise level σ and parameter count set the best possible MIA. Useful for a model-organism check of the "noise dilution" story (first review's B2 idea). Days. |

### Topic 6: papers comparing memorisation / MIA across modalities

| Reference | ID | Finding | Quote | Bite |
|---|---|---|---|---|
| Kowalczuk et al. 2025 (Topic 1) | arXiv 2502.02514 | Same data domain (images), two model types: token AR leaks much more than diffusion. Explanation offered is model type, not entropy. | see Topic 1 | |
| Proboszcz et al. 2025 (Topic 1) | arXiv 2512.09654 | Audio: weak per-sample, strong dataset-level. | see Topic 1 | |
| Chow, Samiullah, Sridhar 2025, *Assessing the Effectiveness of Membership Inference on Generative Music* | arXiv 2512.21762 | Music GAN fairly resistant to MIA. **Already in first review.** | "our findings suggest that music data is fairly resilient to known membership inference techniques" [abs] | – |

**No paper found** that explains a cross-modality difference in MIA strength with information content, entropy, redundancy or tokenisation. This is an open gap the thesis can fill.

---

## 3. Bites

Grades: **Novelty** = done on TS? (✗ not found anywhere, ~ done on text or another modality only, ✓ done on TS). **Cost**: free = on existing `outputs/`; CPU = local, minutes–hours; 1 job = one GPU job; days. **Relevance** to "why weaker on TS" (H/M/L).

| # | Bite | Supporting papers | Novelty | Cost | Relevance |
|---|---|---|---|---|---|
| B1 | **Δ in bits, text vs TS.** Convert stored log-probs to bits; report per value / per token: baseline NLL, Δ for members and non-members, and Δ as a fraction of baseline NLL. Text from `outputs/fig3` (Pythia-410M) and `outputs/fig9` (Pythia-1.4B), TS from Chronos runs. Partly done: TS Δ in nats per step exists (`recall-vs-codec.html` §7: NM\|NM −0.007), the text side and the "fraction of bits" view do not. | Delétang 2024; Ethayarajh 2022; Lu 2023; Theis 2016 | ✗ | free | H |
| B2 | **Scale Jacobian correction.** Δ_density = Δ_token − n·log(s_with / s_without) (bin width in original units = 0.0073 × s). Recompute CoDeC AUC for every scaling variant after the correction. If the "context-scaled" variants start separating, the scaling quirk is bookkeeping, not memorisation. Note the magnitude check: a 10% scale change is 0.105 nats per value, the same order as the per-step Δs we measure (−0.007 to −0.114). Own derivation; needs the scales (stored or recomputable from data). | Gruver 2023 (LLMTime); Theis 2016; Chronos | ✗ | free / CPU | H |
| B3 | **How much a foreign series can say: Δ vs own-history length.** Run CoDeC with own history 32, 64, 128, 512 and a fixed same-dataset prefix. Prediction (Butera; Bialek): the non-member help term grows as own history shrinks, and the member/non-member gap may grow with it. | Butera 2026; Bialek 2001 | ✗ | 1 job | H |
| B4 | **Context-gain curve shape, TS vs text.** Per-value NLL vs context length (and vs foreign-prefix length) for Chronos and Pythia; fit log-saturation vs power law. A log-saturating TS curve means CoDeC's room is small by construction. | Bialek 2001; Takahashi 2018; Lin & Tegmark 2017 | ~ (text only) | 1 job (TS) + free (text partially) | H |
| B5 | **Noise-floor / quantisation share.** For each dataset, estimate the irreducible bits per value: e.g. NLL of Chronos-large on a held-out window vs the floor log2(σ·√(2πe) / w) for residual noise σ (scaled) and bin width w = 0.0073. Example: σ = 0.05 → ≈ 4.8 bits/value; σ = 0.2 → ≈ 6.8 bits/value, against roughly 2–3 bits per text token (to be measured from fig3/fig9, not assumed). Then: does CoDeC AUC per dataset fall as the noise share rises? A stronger version (one job) saves the probabilities of neighbouring bins and re-scores after merging 2^k bins (a lower "rate"). | Theis 2016; Schirrmeister 2020; Finzi 2026; Harutyunyan 2020 | ✗ | CPU (floor) / 1 job (bin merging) | H |
| B6 | **Structure vs noise bits per dataset (epiplexity-style).** Structure ≈ NLL(Chronos-mini) − NLL(Chronos-large), noise ≈ NLL(Chronos-large), from the `alone_*` outputs. Correlate the structure share with per-dataset CoDeC separability. Extends the first review's "stratify by forecastability" idea with a model-based measure instead of spectral entropy. | Finzi 2026; Xu 2020; Goerg 2012 | ✗ | free | M–H |
| B7 | **Local vs global bits.** Score each target position with Chronos given only the last 16–32 values (local) and given 512 (global). Run CoDeC on the global-minus-local bits, or only at positions where the local model is uncertain. Different from the ETS-reference idea the first review warns about (TSFMAudit): the reference here is the same model with a shorter window. | Schirrmeister 2020; Zhang 2021; Serrà 2020 | ✗ | 1 job | M |
| B8 | **Ceiling on cross-series information.** Model-free kNN or Gaussian MI between pairs of series of the same dataset (aligned windows), compared with mean non-member Δ in bits. If the ceiling is high but Δ ≈ 0, Chronos-T5 cannot *use* the information (V-information gap; cf. "trained on single series"). If the ceiling is low, CoDeC cannot work on that dataset with any model. | Catt 2026; Xu 2020; Lin & Tegmark 2017 | ✗ | CPU | H |
| B9 | **Capacity budget, text vs TS.** Back-of-envelope bits in training data vs 3.6 bits/param for Chronos sizes and Pythia-410M. Expected (own arithmetic): both far over capacity, so capacity does not explain the gap; the thesis can state this and move on. | Morris 2025 | ~ | free | L–M |
| B10 | **Token vs continuous likelihood.** Same CoDeC set-up on Chronos (discrete) and Moirai (continuous density); compare after B2's Jacobian correction. Partly done (`outputs/pm1_moirai`). | Kowalczuk 2025; Gruver 2023 | ~ | free (if outputs comparable) | M |

**Most promising, in order:** B2 (free, may explain a known quirk), B1 (free, gives the thesis its unit), B3 (one job, tests the main theoretical prediction), B8 (CPU, separates "no information" from "information the model cannot use"), B5 (noise share).

---

## 4. Excluded but close

| Paper | ID | Reason |
|---|---|---|
| Nalisnick et al. 2019, *Do Deep Generative Models Know What They Don't Know?* | arXiv 1810.09136 | Classic likelihood-OOD failure; abstract not read in this pass. Serrà and Schirrmeister cover the mechanism. |
| Tao & Shokri 2025, *(Token-Level) InfoRMIA* | arXiv 2510.05582 | Information-theoretic MIA formulation, but needs reference models; token-level localisation is a possible later extension, not about modality. |
| White & León 2025, *Forecastability of infectious disease time series* (medRxiv) | 10.1101/2025.04.29.25326677 | Spectral forecastability predicts forecast skill; contentDenied, and the first review already covers spectral entropy / Ω. |
| Montero-Manso & Hyndman, *Principles and Algorithms for Forecasting Groups of Time Series: Locality and Globality* | 10.26180/21529398 | Directly about information shared across series, but contentDenied in scite (repository record only); worth reading from the IJF version. |
| Saha et al. 2026, *A Foundation Model for Instruction-Conditioned In-Context Time Series Tasks* | arXiv 2603.22586 | TS in-context learning from examples, but no information measure. |
| Valmeekam et al. 2023, *LLMZip* | arXiv 2306.04050 | Text-only compression; Delétang covers the idea. |
| Dziedzic et al. 2022, *Dataset Inference for Self-Supervised Models* | arXiv 2209.09024 | Dataset inference in vision encoders; no information-content explanation. |
| Fracarolli et al. 2025, *Embedding-Space Data Augmentation to Prevent MIA in Clinical TS Forecasting* | arXiv 2511.05289 | Already in first review. |
| Wahdany et al. 2026, *Dataset Inference … in Tabular Foundation Models* | arXiv 2610.24278 | Already in first review. |
| Zhang et al. 2025, *Bits for Privacy: Evaluating Post-Training Quantization via MIA* | arXiv 2512.15335 | Already in first review; quantises weights, not inputs. |
| Dębowski 2015/2017/2025 (Hilberg exponents, Hilberg processes) | 10.1109/tit.2015.2470675 etc. | Theory of power-law information in text; Takahashi and Lin & Tegmark give the empirical side more simply. |
| Alemi 2019, *Variational Predictive Information Bottleneck* | arXiv 1910.10831 | Predictive-information bottleneck for representations; no link to memorisation. |

## 5. Verification

`verify_papers` on all kept and close papers: 29 verified, 0 could-not-verify, 0 editorial notices, 0 predatory, 0 contrasting-evidence flags. `report_citations` not called (parent does it).

---
**Parent check (3 Dec):** B2's last sentence is wrong. In S1–S3 the target's scale is the same with and without context, so the log(s_with/s_without) term is zero there and cannot explain why only S5 separates. The correction still matters for Chronos's default scaling and for the ReCaLL / prefix jobs. B3 (shrink own history) is a closed line (no own-history designs; the NH set-up has none).
