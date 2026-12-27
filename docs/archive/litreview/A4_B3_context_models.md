# A4 (CoDeC setup doesn't transfer to TS) and B3 (move to newer / longer-context models)

Lit-review notes, 2026-12-02. All quotes are verbatim from full texts I opened (arXiv HTML pages converted to text, local PDFs read with PDFKit, or the ICML text of ICF). Where math symbols were dropped by the HTML-to-text step I mark it with [·]. Anything I could not check in a primary source is marked **UNVERIFIED**.
Our own reference numbers: CoDeC on Chronos-T5 (context 512, mean scaling, 4096 bins) gives AUC 0.73–0.82. Swapping member and non-member prefixes from the same source gives AUC ≈ 0.5.

---

## 0. Verdicts

| Hypothesis | Verdict | Confidence |
|---|---|---|
| **A4**: CoDeC's text setup does not transfer cleanly to univariate TSFMs | **Partly supported.** The two TS-specific problems (scale contamination, the junction jump) and the fact that "forecasting = ICL" are all documented in the literature. But the literature also shows that (i) text CoDeC already has a fix for transition effects, (ii) TS context does not always help, so there is room for a member vs non-member gap, and (iii) learning-dynamics signals, of which CoDeC is the ICL proxy, do separate contaminated TS datasets (TSFMAudit). Our swap result (AUC ≈ 0.5) argues against the ReCaLL mechanism ("prefix membership matters") carrying over, not against CoDeC's "remaining learning capacity" mechanism. | ~0.65 |
| **B3**: move to newer / longer-context TSFMs | **Worthwhile but constrained.** Most newer SOTA models output only quantiles (Chronos-Bolt, Chronos-2, TiRex, TiRex-2, TimesFM-2.5, Moirai-2.0, Toto-2.0), points (Timer-XL, Time-MoE, TimesFM-1/2) or samples (Sundial). Exact likelihoods remain only for Moirai-1.x, Moirai-MoE, Lag-Llama and Toto-1.0. The best new opportunity is **Chronos-2**: it shares context across series through group attention, normalizes each series separately, and has a released **synthetic-only twin (Chronos-2-synth)** to use as a non-member reference. Corpora are documented for most models, but they overlap heavily (chronos_datasets, GiftEvalPretrain, LOTSA), so clean non-member sets are limited to fev-bench, Chronos Benchmark II, BOOM and post-cutoff data. | ~0.6 |

---

## 1. Hypothesis A4: does the CoDeC setup transfer to TS?

### 1a. What CoDeC / ReCaLL / Con-ReCall actually claim about the mechanism (text)

| # | Claim | Reference | Location | Quote (≤40 words) | Domain |
|---|---|---|---|---|---|
| T1 | Context helps unseen data and hurts memorized data | Zawalski et al., 2026, *Detecting Data Contamination in LLMs via In-Context Learning* (CoDeC), ICLR 2026, arXiv 2510.27055 | §2.2 Key Idea | "When given an unseen dataset, adding in-context samples taken from that dataset usually improves the model's confidence … However, if the model has memorized the dataset, the in-context samples not only provide little new information but also disrupt memorization patterns" | text |
| T2 | CoDeC is an ICL proxy for fine-tuning ("remaining learning capacity") | same | App. A.4 | "Hence, in essence, CoDeC measures the remaining learning capacity for the target dataset. If the model has already been trained on the data, it has little capacity left to learn" | text |
| T3 | In text, examples are joined with a separator and the first target tokens are discarded because of the transition | same | App. (Fig. 10 discussion, p. 21) | "prepending it to the target sequence (connected with two newlines) … For better stability, we ignore the first 10 tokens of the target sequence to exclude the influence of transitions between texts." | text |
| T4 | Unrelated, diverse samples make context act like noise, so even unseen data scores high | same | App. A.3.2 | "In large, diverse datasets with unrelated samples, minimal information sharing between datapoints occurs. Hence, additional context may not improve predictions and can act as random noise, potentially yielding CoDeC scores up to 60%" | text |
| T5 | CoDeC measures reliance on priors, not strict membership | same | App. A.5 | "Importantly, it does not indicate strict membership of a dataset in the training corpus." | text |
| T6 | Larger models get lower CoDeC scores | same | App. A.3.2 | "larger models within families show slightly lower CoDeC scores. This trend intensifies at larger scales." | text |
| T7 | ReCaLL: the **non-member** prefix produces the signal | Xie et al., 2024, *ReCaLL*, EMNLP 2024, arXiv 2406.15968 | §1 | "conditioning member data on non-member prefix induces a larger decrease in LL compared to conditioning non-member data on other non-members." | text |
| T8 | ReCaLL: a member prefix gives no useful shift | same | §5.3 "Why Non-member Prefixes?" | "conditioning both member and non-member data with a member prefix does not result in significant changes in LL compared to their unconditional LL." | text |
| T9 | ReCaLL: the change is concentrated in the first target tokens (text analogue of our "jump") | same | §5.3 Token-level Analysis | "Most changes occur in the beginning tokens for all settings, especially the first few tokens." | text |
| T10 | ReCaLL's authors admit the mechanism is not understood | same | §7 Limitations | "the theoretical analysis of why it works is limited in this work." | text |
| T11 | Con-ReCall: the effect is symmetric. Same-membership prefixes raise LL, cross-membership prefixes lower it | Wang et al., 2024, *Con-ReCall*, arXiv 2409.03363 (venue **UNVERIFIED**) | §3.2 | "Member prefixes boost log-likelihoods for member data but reduce them for non-member data, with non-member prefixes having the opposite effect." | text |

**Implication for our swap result.** ReCaLL (T7, T8) and Con-ReCall (T11) both predict that the prefix's **membership** changes the target's score. We observe AUC ≈ 0.5 when we swap prefix membership. In TS, then, the signal is not ReCaLL's "membership of the prefix" effect. It fits CoDeC's T2 reading better: how much the model can still learn from extra same-source data.

### 1b. Critiques of the text mechanism (distribution shift etc.)

| # | Claim | Reference | Location | Quote | Domain |
|---|---|---|---|---|---|
| C1 | MIA benchmarks with members and non-members from different time periods measure distribution shift | Das, Zhang & Tramèr, 2024, *Blind Baselines Beat MIAs for Foundation Models*, DATA-FM @ ICLR 2025 / IEEE DLSP 2025, arXiv 2406.16201 | §1 | "we design "blind" attacks, which completely ignore the target model, and outperform all reported results from state-of-the-art MI attacks" | text (+vision) |
| C2 | Apparent MIA success comes from temporal shift | Duan et al., 2024, *Do MIAs Work on LLMs?*, COLM 2024, arXiv 2402.07841 | Abstract | "this apparent success can be attributed to a distribution shift, e.g., members and non-members are seemingly drawn from identical domain but with different temporal ranges." | text |
| C3 | ReCaLL's reply: it beats a text classifier on Temporal Wiki/arXiv (81.2 vs 79.9; 76.0 vs 75.6) but loses on WikiMIA (95.2 vs 98.7) | ReCaLL | §5.3, Table 8 | "RECALL surpasses text classifier performance on both Temporal Wiki and Temporal arXiv datasets, while the text classifier shows superior results on WikiMIA." | text |
| C4 | CoDeC reacts to distributional overlap rather than to split-level membership | Zarzecki, Dubiński & Cygert, 2026, *The Reliability Gap in Benchmark Auditing*, arXiv 2606.03305 (local PDF) | §5.1 Findings | "CoDeC assigns high contamination scores to both splits when distributions are similar … indicating sensitivity to distributional overlap rather than precise membership." | text |
| C5 | CoDeC scores fall with model size rather than tracking training splits | same | §5.2 | "the scores decrease with model size" (OLMo 2, GSM8K/MMLU/DROP) | text |
| C6 | Counter-view: domain shift cannot explain why helpful context hurts seen data | Lau, Pawlicki, Dubiński & Cygert, 2026, *Uncovering the Tells*, arXiv 2611.30639 | §4 results | "Mechanistically, domain shift alone is difficult to reconcile with helpful semantic context actively hurting predictions on seen datasets" | text |
| C7 | Mechanism framed as induction-head copying overriding memorized priors | same | Related work | "in-context copying mechanisms such as induction heads (Olsson et al., 2022) let the prompt override these memorized priors. Context-induced shifts can thus quantify contamination" | text |

TS analogue of C1/C2: in TS, member and non-member *datasets* usually differ in frequency, domain and smoothness. TSFMAudit states this directly for TS (B-T1 below).

### 1c. (a) What "in-context learning" means for TSFMs: "forecasting IS ICL"

| # | Claim | Reference | Location | Quote | Domain | PRO/AGAINST A4 |
|---|---|---|---|---|---|---|
| I1 | TSFM papers call using one's own history ICL | Auer et al., 2025, *TiRex*, NeurIPS 2025, arXiv 2505.23719 | §1 | "The dominance of transformer architectures echoes their strong in-context learning capabilities (an essential property for zero-shot forecasting)" | TS | PRO (context = forecasting signal for everyone) |
| I2 | In Chronos-2, ICL means multivariate, covariate and cross-series sharing | Ansari et al., 2025, *Chronos-2*, arXiv 2510.15821 | §1 | "Its enhanced ICL capabilities also improve univariate forecasting by enabling cross learning, where the model shares information across univariate time series in the batch, leading to more accurate predictions." | TS | neutral |
| I3 | Zero-shot TS forecasting largely copies motifs from the context ("context parroting") | Zhang & Gilpin, 2025, *Zero-shot forecasting of chaotic systems*, ICLR 2025, arXiv 2409.15771 | §5.3 | "This suggests that much of Chronos's performance arises from its ability to parrot context sequences" | TS | PRO (context always provides copy material) |
| I4 | Parroting and induction heads; a naive parroting model beats TSFMs | Zhang & Gilpin, 2026, *Context parroting*, ICLR 2026, arXiv 2505.11349 | Abstract | "foundation models often forecast through a simple parroting strategy, and when they are not parroting they exhibit some shared failure modes such as converging to the mean." | TS | PRO; also suggests the mechanism is the same as text (induction heads, cf. C7) |
| I5 | Longer context helps both in-domain and zero-shot data | Ansari et al., 2024, *Chronos*, TMLR 2024, arXiv 2403.07815 | §5.6 Context length | "We observe improvements on both in-domain and zero-shot metrics as context length increases up to 1024" | TS | PRO (context helps members too, which shrinks the gap) |
| I6 | More same-dataset examples help monotonically (TimesFM-ICF) | Faw, Sen, Zhou & Das, 2025, *In-Context Fine-Tuning for TSFMs*, ICML 2025 (PMLR 267), arXiv 2410.24087 | §6.4.1 (arXiv v1) | "We can see a monotonic increase in performance with more in-context examples." | TS | PRO |
| I7 | ICF matches fine-tuning, so TS ICL ≈ fine-tuning (same assumption as CoDeC T2) | same | §6.3 (v1) | "This shows that in-context fine-tuning can sometimes be better than per-dataset fine-tuning, even though we do not perform any gradient updates!" | TS | AGAINST (CoDeC's "ICL ≈ fine-tuning" premise holds in TS) |
| I8 | Cross-series context does **not** always help. Learned group attention can hurt ICL groups | Fore et al., 2026, *Pooling Helps, Learned Weighting Hurts In-Context: Decomposing Group Attention*, workshop preprint ("Foundation Models for Temporal Systems"), arXiv 2610.01831 | §3.1 | "On 4 of the 10 ICL configurations the full mechanism ends up worse than not attending across variates at all, which is true of none of the 10 multivariate ones" | TS | AGAINST ("context always helps" is false; there is room for a sign flip) |
| I9 | Phase alignment of in-context windows matters | same | §1 | "learned Q/K weighting helps only multivariate groups and is harmful for ICL. Phase-aligning ICL groups removes most of the harm." | TS | design hint |
| I10 | Chronos-2: cross-series ICL gains are modest except when history is short | Chronos-2 | §5.2 | "On the multivariate subset of fev-bench, ICL yields only modest gains over univariate inference" and the gain is "especially strong on Chronos Benchmark II … which contains many tasks with short contexts." | TS | AGAINST (helps less when history is long, so a gap is possible) |
| I11 | Unrelated series are not useful context: ICF excluded Wiki | ICF | §5 Dataset Mixture | "The Wiki datasets contain millions of time-series that correspond to a wide variety of articles, which need not be related to each other." | TS | parallels CoDeC T4 (diverse datasets give noise) |
| I12 | Text LLMs forecast TS zero-shot; their authors argue memorization is unlikely | Gruver et al., 2023, *LLMTime*, NeurIPS 2023, arXiv 2310.07820 | App. B | "the time series datasets are unlikely to appear in GPT-3's training data sufficiently frequently to lead to memorization, as memorization increases in proportion with redundancy" | TS-via-LLM | AGAINST strong memorization in TS (bears on MIA difficulty in general) |

### 1d. (b) Concatenating other series as context: separators, group attention, any-variate

| # | Claim | Reference | Location | Quote | Domain | PRO/AGAINST A4 |
|---|---|---|---|---|---|---|
| S1 | **Naive concatenation of series confuses a TSFM. ICF needs a learned separator** | ICF (ICML 2025) | §4.1 "Separators for In-context examples" | "If we naïvely concatenate multiple in-context examples (e.g., linear trends, Figure 3(a)) together, then the combination of these trends may appear to the model as an entirely different time-series (e.g., a triangle wave" | TS | **PRO (strong)**: this is exactly our jump problem |
| S2 | ICF's fix | same | §4.1 | "Therefore, we choose to insert a common learnable separator token after each in-context example." | TS | PRO: base TimesFM / Chronos-T5 have no such token |
| S3 | Separator alone is not enough. The model must attend to it, and ICF needed continued pretraining plus NoPE positional encoding | same | §4.2–4.3 | "if the model did not attend to the separator tokens, then we could never hope to distinguish between the two scenarios from Figure 3(a) and Figure 3(b)." | TS | PRO: a base univariate model cannot be "prompted" this way without retraining |
| S4 | ICF has no ablation that measures performance without separators (checked both arXiv v1 and the ICML text) | ICF | — | (no quote: absence) | TS | gap |
| S5 | ICF does not describe how each in-context example is normalized. TimesFM base normalizes by the first patch of the whole context (see N3), so with a prefix the scale comes from the first example. Per-example handling is **UNVERIFIED** | ICF / TimesFM | §4.4 / §4 | — | TS | open question |
| S6 | Chronos-2 avoids temporal concatenation: series share information across the batch axis | Chronos-2 | §1 | "Rather than extending the context by concatenating targets and covariates, the group attention layer shares information within groups across the batch axis, allowing it to scale gracefully with the number of variates." | TS | **Gives an alternative without a jump** |
| S7 | Group = same source series is an officially supported grouping, and "full cross learning" is a documented inference mode | Chronos-2 | §3.2 / §3.4 | "a set of time series with shared source or metadata: this grouping enables the model to perform cross learning across items by making joint predictions for related time series (also referred to as few-shot learning)" | TS | design |
| S8 | Group attention has no positional encoding over group members | Chronos-2 | §3.2 | "Since time series within a group lack a natural ordering, the group attention layer omits positional embeddings." | TS | no "prefix order" effect |
| S9 | Moirai's any-variate attention flattens variates into one sequence and uses variate-ID attention biases, so it has a learned "different series" signal | Woo et al., 2024, *Moirai*, arXiv 2402.02592 (ICML 2024 **UNVERIFIED**) | §3.1.2 | "One of our proposed modifications to extend the architecture to the any-variate setting is to "flatten" multivariate time series, considering all variates as a single sequence." | TS | alternative separator-like mechanism plus exact likelihood |
| S10 | Toto was *trained* with unrelated series shuffled together as variates, so unrelated cross-series context is in-distribution | Cohen et al., 2025, *Toto / This Time is Different*, arXiv 2505.14766 | App. B | "we randomly combine variates from either Datadog, open source datasets (GIFT-Eval pretrain and Chronos datasets), and/or synthetic data with a probability of 14%" | TS | design |
| S11 | Chronos training already mixes series: TSMixup takes convex combinations of scaled series from different datasets | Chronos | §4.1 | "TSMixup randomly samples a set of base time series from different training datasets, and generates new time series based on a convex combination of them" | TS | "member" Chronos inputs are partly mixtures. Weakens exact-series memorization |
| S12 | Chronos-2 uses a REG token as the separator between context and future patches only, not between series | Chronos-2 | §3.2 | "we include a special REG token which serves both as a separator token and an attention sink" | TS | — |

### 1e. (d) Normalization and scaling: how they interact with a prepended prefix

| # | Model | Normalization statistic is computed from … | Quote | Consequence of gluing a prefix in time |
|---|---|---|---|---|
| N1 | Chronos-T5 (our model) | mean of absolute values over the **whole context** | "Mean scaling normalizes individual entries of the time series by the mean of the absolute values in the historical context." (Chronos §3.1) | prefix changes the target's scale, and therefore its tokens. **Our problem (1) follows directly from the design** |
| N2 | Chronos-2 | mean/std **per series (dimension)**, then arcsinh | "Each historical value … normalized … where [μ] and [σ] are the mean and standard deviation of the historical values" + "During tokenization, each dimension of [·] is processed independently by the model." (§3.1) | with group-attention context the **target's scale is untouched** |
| N3 | TimesFM 1.0 | mean/std of the **first input patch** of the context | "the context of each time-series is scaled by the context mean and standard deviation of the first input patch in the context." (TimesFM §5/App.) | prefix **fully determines** the scale (worse than Chronos) |
| N4 | Moirai-2.0 | first 30 % of the series | "We aim to avoids this by computing normalization statistics solely from the first 30[%] of the time series" (Moirai 2.0, §3) | prefix determines scale |
| N5 | Moirai-MoE | masked leading segment ("masking ratio") | "applying a causal normalizer to each patch is the most effective way to achieve accurate normalization." (Moirai-MoE §3) | prefix determines scale |
| N6 | Toto | causal per-patch statistics, clipped by full-variate variance | "computing normalization statistics from the entire series would leak information from future time steps." (Toto §3) | prefix affects early-patch stats; target patches less affected |
| N7 | TiRex | z-score per instance | "TiRex applies instance normalization to each time series (Kim et al., 2021)." (TiRex §2) | prefix changes scale |
| N8 | Lag-Llama | median / IQR of the context window | "This procedures normalizes the series by removing the median and scaling according to the Interquartile Range (IQR)" (Lag-Llama §4.4) | prefix changes scale |
| N9 | Moirai 1.x | instance normalization | "(non-learnable) instance normalization (Kim et al., 2022) is applied to inputs/outputs" (Moirai §3.1) | per-variate scaling in uni2ts is **UNVERIFIED** from the paper |
| N10 | Time-LLM | RevIN per channel | "Each input channel is first individually normalized to have zero mean and unit standard deviation via reversible instance normalization (RevIN)" (Jin et al., ICLR 2024, arXiv 2310.01728, §3.1) | — |
| N11 | General | RevIN motivation | "Statistical properties such as mean and variance often change over time in time series, i.e., time-series data suffer from a distribution shift problem." (Kim et al., ICLR 2022, RevIN abstract, via mlanthology.org) | instance norm exists *because* windows differ in level and scale. A prefix from another series is an artificial distribution shift |
| N12 | LLMTime | percentile rescaling of the whole series | "we scale values down so that the [α]-percentile of rescaled time series values is [·]" (LLMTime §3) | same issue for LLM forecasters |

**Takeaway for A4.** Every univariate model that computes scale over the context (N1, N3–N8, N12) has our problem (1), and models that use "first patch / first 30 %" statistics have it worse. Only per-series normalization combined with cross-series attention (N2, Chronos-2; and in principle Moirai any-variate, if scaling is per variate, **UNVERIFIED**) avoids it by design. A model-agnostic workaround: compute the target's scale from the target alone and keep it fixed in both conditions, which needs access to the tokenizer or scaler.

### 1f. PRO / AGAINST summary for A4

**PRO (CoDeC setup does not transfer as is)**
1. Naive concatenation creates a spurious series ("triangle wave"). The TSFM that does use other series in context needed a learned separator plus continued pretraining (S1–S3). Our first-step jump is this effect.
2. A prepended prefix changes the target's normalization in almost every univariate TSFM (N1, N3–N8). There is no text equivalent: LLM tokens are scale-free.
3. Forecasting itself is called ICL, and TSFMs copy motifs from context (I1, I3, I4). Context therefore helps member and non-member series alike (I5, I6), which shrinks the gap.
4. Our swap AUC ≈ 0.5 contradicts the ReCaLL/Con-ReCall mechanism (T7, T8, T11): prefix membership does not matter in TS.
5. For TS datasets with unrelated series (Wiki, M4-like), context behaves like noise (T4, I11). CoDeC itself warns that such datasets score up to 60 % even when unseen.

**AGAINST (it transfers, with fixes)**
1. Text CoDeC already discards the first 10 target tokens "to exclude the influence of transitions between texts" (T3). ReCaLL shows the same concentration in the first tokens (T9). Dropping the first k target steps is the direct TS analogue of the jump fix.
2. Context does not always help in TS (I8, I10), so a sign flip (CoDeC's "Δ < 0") is possible.
3. CoDeC's core premise ("ICL ≈ fine-tuning; members have little learning capacity left", T2) holds in TS: ICF ≈ fine-tuning (I7), and TSFMAudit finds that fine-tuning dynamics separate contaminated TS datasets (B-T2). CoDeC is the cheap ICL version of TSFMAudit's probe.
4. Our AUC 0.73–0.82 shows a usable signal despite problems (1) and (2).
5. Chronos-2 group attention (S6–S8) and Moirai any-variate attention (S9) provide cross-series context with no temporal glue and, for Chronos-2, no rescaling of the target. The concatenation issue is an artifact of the univariate interface, not of TS.
6. Mechanistic common ground: both text (C7) and TS (I4) explain ICL through induction-head-style copying. The text explanation for why context *hurts* memorized data (copying overrides memorized priors) could carry over in principle. No TS evidence yet (**gap**).

---

## 2. Hypothesis B3: move to newer / longer-context models

### 2a. Model table

Legend: **Lik** = exact likelihood available; **Q** = quantiles only; **P** = point only; **S** = samples only.

| Model | Org | Params / sizes | Architecture | Patch | Output | Max context | Corpus documented? Usable non-member sets | Source |
|---|---|---|---|---|---|---|---|---|
| Chronos-T5 (our current model) | Amazon | 8M–710M (tiny…large) | encoder-decoder T5; point-level tokens (mean scale + 4096 bins) | none (1 value = 1 token) | **Lik** (categorical over bins; piecewise-uniform density possible, cf. LLMTime) | 512 | Yes (training datasets + TSMixup + KernelSynth). Benchmark II = 27 held-out zero-shot datasets | arXiv 2403.07815 §3, §5 |
| Chronos-Bolt | Amazon | 9M / 21M / 48M / 205M | T5 enc-dec, patched, direct multi-step | 16 | **Q** (0.1…0.9) | 2048 (config.json) | Card says "nearly 100 billion time series observations". TiRex paper: "all Chronos models do have the same overlap as TiRex". Exact list **UNVERIFIED** | HF amazon/chronos-bolt-base (+config.json) |
| Chronos-2 | Amazon | 120M; 28M small; **120M chronos-2-synth (synthetic only, released)** | **encoder-only** T5-style, time attention + **group attention** | 16 (config.json) | **Q** (21 levels 0.01–0.99) | 8192 | Yes: Table 6 lists real datasets (subsets of Chronos + GIFT-Eval pretrain) plus synthetic. fev-bench and Chronos Benchmark II not seen. GIFT-Eval test portions not seen, but "partial overlap with the training portions" | arXiv 2510.15821; HF amazon/chronos-2, autogluon/chronos-2-synth |
| TiRex | NX-AI | 35M | xLSTM (sLSTM, recurrent, causal) | 32 | **Q** (9) | 2048 (trained) | Yes: chronos_datasets (+TSMixup), parts of GiftEvalPretrain, synthetic. GiftEval-ZS & Chronos-ZS subsets | arXiv 2505.23719 §3; HF NX-AI/TiRex |
| TiRex-2 | NX-AI | 38.4M uni + 44.1M MV | recurrent xLSTM + asymmetric group attention | **UNVERIFIED** | **Q** (9) | long-context post-training (value **UNVERIFIED**) | Yes: chronos_datasets + lotsa_data. **Separate per-benchmark zero-leakage checkpoints** were trained. Whether they are released is **UNVERIFIED** | arXiv 2607.01204; HF NX-AI/TiRex-2 |
| TimesFM 1.0 | Google | 200M | decoder-only | in 32 / out 128 | **P** (MSE). Quantile heads optional | 512 | Partly (Google Trends, Wiki pageviews, synthetic + public) | arXiv 2310.10688 |
| TimesFM 2.0 | Google | 500M | decoder-only | 32 | P + quantiles | 2048 (README "up from 2048") | TimesFM-1 set + LOTSA subset (per TSFMAudit App. A.2) | TSFMAudit; GitHub google-research/timesfm |
| TimesFM 2.5 | Google | 200M (+30M optional quantile head) | decoder-only | **UNVERIFIED** | P + **Q** (10th–90th) | 16k | GiftEvalPretrain, Wikimedia pageviews (cutoff Nov 2023), Google Trends (cutoff EoY 2022), synthetic. **Post-cutoff Wiki/Trends data are natural non-members** | HF google/timesfm-2.5-200m-pytorch; GitHub |
| TimesFM-ICF | Google | (TimesFM base, d=1280) | decoder-only + learned separator, NoPE | 32 | P (MSE) | up to 50 examples × 512 | continued pretraining on Table 1 datasets minus Wiki. Released checkpoint **UNVERIFIED** (not mentioned in blog or README) | ICML 2025; arXiv 2410.24087 |
| Moirai 1.0/1.1 | Salesforce | 14M / 91M / 311M | **masked encoder**, any-variate attention | multi-size (e.g. 8–128; 32/64 used) | **Lik** (mixture: Student-t, NB, log-normal, low-var normal) | up to 5000 (Sundial Table 6) | Yes: LOTSA (27B obs). GIFT-Eval authors also trained a **non-leaking Moirai** on GIFT-Eval Pretrain ("Moirai-Leakage" comparison). Its public release is **UNVERIFIED** | arXiv 2402.02592; GIFT-Eval App. F.2 |
| Moirai-MoE | Salesforce | 11M / 86M activated; base 0.9B total | **decoder-only**, sparse MoE, flattened variates | single (value **UNVERIFIED**) | **Lik** (mixture distribution) | **UNVERIFIED** | Yes: LOTSA. 10 OOD datasets not in LOTSA | arXiv 2410.10469 |
| Moirai 2.0 | Salesforce | 11.4M (small) | decoder-only, univariate, multi-token prediction | single | **Q** (quantile loss) | **UNVERIFIED** | Partly: GIFT-Eval pretrain+train (non-leaking), Chronos mixup, KernelSynth, **internal Salesforce operational data (undisclosed)** | arXiv 2511.11698; HF Salesforce/moirai-2.0-R-small |
| Toto 1.0 | Datadog | 151M | decoder-only, factorized space-time attention | **UNVERIFIED** | **Lik** (Student-T mixture) | paper evaluates at 2048; code examples use 4096 | **Partly**: ~1T points of internal Datadog data (not public) + GiftEvalPretrain + non-overlapping chronos_datasets + ~1/3 synthetic. BOOM (staging environment) held out | arXiv 2505.14766; HF Datadog/Toto-Open-Base-1.0 |
| Toto 2.0 | Datadog | **UNVERIFIED** | — | — | **Q** (9 levels) | — | — | GitHub DataDog/toto README |
| Sundial | Tsinghua (thuml) | 32M / 128M / 444M | decoder-only + TimeFlow (flow matching) | 16 | **S** (generated samples; no closed-form likelihood) | 2880 | Partly: TimeBench (~1T points). Several public sets plus "substantial real-world time series" collected. Evaluation datasets excluded | arXiv 2502.00816 §4.2, App. A; HF thuml/sundial-base-128m |
| Timer-XL | thuml | 84M | decoder-only causal ("TimeAttention") | 96 | **P** | 2880 | Yes: UTSD + LOTSA (260B) | arXiv 2410.04803; HF thuml/timer-base-84m |
| Lag-Llama | Rasul et al. | small (exact count **UNVERIFIED**) | decoder-only (LLaMA), lag-feature tokens | none (lags) | **Lik** (Student-t) | 32 consecutive steps + lags | Yes: per-dataset pretrain vs downstream listed (Table 3) | arXiv 2310.08278 §4 |
| Time-MoE | Shi et al. | 50M / 200M / 2.4B total | decoder-only MoE, point-wise tokens | none | **P** (Huber, multi-resolution heads) | 4096 | Yes: Time-300B (open). 6 LSF benchmarks excluded | ICLR 2025; arXiv 2409.16040 |
| Kairos (in TSFMAudit) | — | — | — | — | — | — | "Predictability-Stratified" corpus from Chronos + Moirai data + synthetic | TSFMAudit App. A.2 |

### 2b. PRO / AGAINST for B3

**PRO**
| # | Claim | Reference | Location | Quote | Domain |
|---|---|---|---|---|---|
| B-P1 | Chronos-2 offers cross-series context (group attention) with per-series normalization. This removes both of our TS problems by design | Chronos-2 | §1, §3.1 | see S6, N2 | TS |
| B-P2 | A same-architecture synthetic-only twin exists and is released, which gives a reference for "how much context helps a model that has never seen real data" | Chronos-2 | §5.4 | "On Chronos Benchmark II and GIFT-Eval, this model (Chronos-2-Synth) performs only slightly below the version with real data in its pretraining corpus" | TS |
| B-P3 | Leakage-controlled twins exist for other families too (non-leaking Moirai; TiRex-2 per-benchmark checkpoints) | GIFT-Eval (Aksu et al., 2024, arXiv 2410.10393) App. F.2; TiRex-2 §4 | GIFT-Eval: "we pre-trained a new series of Moirai models on our GIFT-Eval pre-training data" / TiRex-2: "To rule out training-test leakage, we pretrain a separate checkpoint per benchmark, with overlapping datasets removed" | TS |
| B-P4 | TSFMs do memorize training sets measurably: leakage boosts scores, more so at longer horizons | GIFT-Eval | App. F.2 | "In most cases, data leakage from training sets can boost performance on the corresponding test sets, with this effect becoming more pronounced as prediction length increases." | TS |
| B-P5 | Longer horizons raise MIA vulnerability in forecasting | Johansson et al., 2025, *Privacy Risks in TS Forecasting: User- and Record-Level MI*, arXiv 2509.04169 | Abstract | "vulnerability increases with longer prediction horizons and smaller training populations, echoing trends observed in large language models." | TS (task-specific models) |
| B-P6 | Exact-likelihood options remain: Moirai mixture NLL, Moirai-MoE, Lag-Llama Student-t, Toto Student-T mixture | Moirai §3.1.3; Lag-Llama §4.3; Toto App. A.5 | Moirai: "We optimize the negative log-likelihood of the mixture distribution" | TS |
| B-P7 | Corpora are documented well enough for proxy labels. TSFMAudit built labels for 6 TSFMs over 137 datasets | Li et al., 2026, *TSFMAudit*, arXiv 2605.26161 (local PDF) | §5.1, Table 1 | "We construct proxy labels by comparing each TSFM's documented training sources against benchmark metadata." | TS |
| B-P8 | Post-cutoff data as non-members: TimesFM-2.5's Wiki/Trends cutoffs are stated. LLMTime used post-cutoff series for the same purpose | TimesFM-2.5 card; LLMTime App. B | LLMTime: "we also perform a direct experiment to show GPT-3 also demonstrates strong performance when evaluated on time series recorded after its training data cutoff date" | TS |

**AGAINST**
| # | Claim | Reference | Location | Quote | Domain |
|---|---|---|---|---|---|
| B-A1 | Most new SOTA TSFMs output quantiles only, so there is no log-likelihood for CoDeC's Δ | Chronos-2 §3.3; TiRex §2; Moirai 2.0 §3 | Moirai 2.0: "Moirai 2.0 replaces masked-encoder training, multi-patch inputs, and mixture-distribution outputs with a simpler decoder-only architecture, single patch, and quantile loss." | TS |
| B-A2 | Static loss is a weak membership signal in TS: easy series have low loss anyway | TSFMAudit | §1 | "a smooth seasonal series may also yield loss far below the normal generalization level even when the model has never seen it before, making static loss or perplexity-style criteria unreliable" | TS |
| B-A3 | Loss and LiRA-ratio baselines are weak on real TSFMs | TSFMAudit | §5.2 | "static-loss baselines and LiRA-inspired ratios are weak detectors." | TS |
| B-A4 | Corpora overlap across models, and labels are fuzzy: one model's training data is another's test set; renamed and rescaled copies exist | Meyer et al., 2025, *Rethinking Evaluation in the Era of TSFMs: (Un)known Information Leakage*, arXiv 2510.13654 | §1, §3.1 | "one model's pre-training corpus is another model's test set" / "the dataset "Elecdemand" from the Monash Repository is a scaled subset ([·]) of "Australian Electricity Demand"." | TS |
| B-A5 | **Indirect leakage**: temporally overlapping correlated series leak information even when the target series is absent. Non-members "from the same source and time window" are not clean | Meyer et al. | §3.2 | "When correlated training and test series overlap temporally, a sufficiently f…" (sentence cut off in the HTML extraction); see the S&P-500 / COVID experiment in the same section | TS. Relevant to our same-source prefix design |
| B-A6 | TSFMAudit's labels are only "documented exposure" | TSFMAudit | App. A.2 | "A zero label should be interpreted as no documented evidence in official sources, rather than as evidence that overlap is absent." | TS |
| B-A7 | Some newer corpora are partly proprietary (Toto: Datadog internal; Moirai 2.0: internal Salesforce ops data; Sundial: collected data), so negatives cannot be certified | Toto card; Moirai-2.0 card; Sundial App. A | Sundial: "we collected substantial real-world time series from various domains such as finance, IoT, meteorology, and healthcare" | TS |
| B-A8 | Anti-memorization augmentations in newer training pipelines | Toto App. B; Chronos TSMixup (S11) | Toto: "We introduce random time offsets to prevent memorization caused by having series always align the same way with the patch grid." | TS |
| B-A9 | Larger or newer models show less memorization in CoDeC (text) | CoDeC App. A.3.2 (T6); Reliability Gap §5.2 (C5) | see T6 | text |
| B-A10 | Longer context gives more copying material for every series (I3–I5), so "context helps" saturates for members and non-members alike | Chronos §5.6; Zhang & Gilpin | see I5 | TS |

---

## 3. Existing MIA / contamination work on TS models

| Work | What | Signal | Key quote / note |
|---|---|---|---|
| Li et al., 2026, **TSFMAudit**, arXiv 2605.26161 (local PDF) | First pretraining-contamination audit for TSFMs; dataset level; 6 TSFMs (Chronos, TiRex, Moirai 1/2, TimesFM 2.0, Kairos), 137 datasets | Fine-tuning probe dynamics (loss drop, parameter displacement) + reference models | "contamination manifests as unusually efficient adaptation: after a fine tuning probe, contaminated datasets tend to exhibit faster loss reduction with smaller backbone movement." **No context-based (CoDeC/ReCaLL) baseline** among its 10 baselines (raw loss, loss-drop, LiRA ratio, TS Min-K FFT, dynamics) |
| Koren et al., 2024, *MIAs Against Time-Series Models*, ACML 2024 workshop (PMLR 260), arXiv 2407.02870 | Task-specific forecasters (LSTM, TCN, DLinear, PatchTST, TimesNet, NFT) on EEG/ECG | Attack classifier on MSE, MASE, trend (polynomial) and seasonality (2-D DFT) features | "However, MIA against time-series prediction models, has not yet been properly researched." |
| Johansson et al., 2025, arXiv 2509.04169 | Record- and user-level MIA on LSTM / N-HiTS | Multi-signal LiRA (diagonal Gaussian over signals, 64 shadow models) + Deep Time Series attack | "We model the signals for each group v as multivariate Gaussian distributed" (§IV-A) |
| LBRM (arXiv 2505.03490; extended version 2603.24213) | TS **imputation** models | loss vs reference model | "The LBRM method leverages a reference model to enhance the accuracy of membership inference attacks" |
| Gupta et al., 2021, MIDL 2021, arXiv 2105.02866 | MIA on deep **regression** (brain-age) | prediction/loss based | "We correctly identified whether an MRI scan was used in model training with a 60% to over 80% success rate" |
| Meyer et al., 2025 (arXiv 2510.13654); GIFT-Eval App. F.2; TiRex §3 | Leakage audits of TSFM benchmarks (not MIA) | dataset lineage | see B-A4, B-P4. TiRex: "TimesFM, and Moirai have additional overlapping datasets and additionally also have overlaps with the Chronos-ZS benchmark." |
| Carvalho & Cordy, 2026, arXiv 2606.26021 | MIA on **in-context** rows of tabular FMs (not pretraining data) | attention concentration (AMIA) | different threat model: membership in the *context set*. Shows ICL attention itself leaks |

---

## 4. Citation-context findings (Semantic Scholar /citations, used in place of scite)

**ReCaLL (arXiv 2406.15968)**: 91 citing papers returned. No time-series paper among them (grep for "time series / forecast" found nothing).
- Supporting the mechanism: Lau et al. 2026 (*Uncovering the Tells*): "Context-induced shifts can thus quantify contamination (Xie et al., 2024; Zawalski et al., 2026; Yi & Li, 2026)". Same paper: "context interferes with the exact-match priors of memorized text (Xie et al., 2024; Zawalski et al., 2026)."
- Contrasting / critical: *Information-Theoretic Membership Inference for Granular Quantification of Memorization* (2026; read only as a citation context, paper itself not opened): "the ReCaLL attack in MIMIR explicitly uses non-members in the evaluation set as its "non-member" prefix … Hence, the current implementation of the ReCaLL attack in MIMIR is incorrect."
- Contrasting (weak transfer): *MIAs Against Fine-tuned Diffusion Language Models* (arXiv 2601.20125): "Traditional LLM MIAs (Fu et al., 2024; Xie et al., 2024; Wang et al., 2025; Duan et al., 2023) show limited effectiveness when applied to DLMs". *Window-based MIAs* (2601.02751) reports ReCall AUC ≈ 0.51–0.53 on its fine-tuning benchmark.
- Contrasting (other stage): *Detecting Data Contamination from RL Post-training* (2510.09259) reports Recall AUC 0.49–0.55 on AIME.
- *Lost in Modality* (2512.03121): "in-distribution membership inference is still very difficult for well-generalized large language models".

**CoDeC (arXiv 2510.27055)**: 10 citing papers.
- Supporting: Lau et al. 2026 (black-box LCS "approaches the gray-box CoDeC"). *Structural Chain-of-Thought* (2610.15107) applies CoDeC with "a single in-context example (n = 1), average the per-sample delta over 5 random context draws, and exclude the first 10 predicted tokens", which confirms the first-tokens exclusion as practice.
- Contrasting: Zarzecki et al. 2026 (Reliability Gap; C4, C5).
- *HIFICL* (2603.12760) cites CoDeC as empirical support for "ICL as inference-time finetuning".
- No time-series citer.

**Chronos-2 (arXiv 2510.15821)**: about 200 citing papers scanned, filtered for ICL, leakage and membership terms.
- Most relevant: Fore et al. 2026 (I8, I9) ablates group attention at inference.
- *Evaluating TSFMs for Electricity Price Forecasting: Contamination Risk…* (2607.02623): "Data contamination is a major challenge in evaluating TSFMs … because pretraining corpora are large, heterogeneous, and often not fully or clearly disclosed."
- A Nordic carbon-intensity preregistration (2611.02895) notes that "a name match cannot rule out that Nordic data entered through aggregated datasets."
- **No citing paper uses group attention for membership inference or contamination detection.**

---

## 5. How to score context-perturbation MIA with quantile or point models

Δ(x) = score(target | context) − score(target | no context), with the same sign convention as CoDeC. Options, from most to least likelihood-like:

1. **Use a model with an exact likelihood** (Moirai-1.x mixture NLL; Moirai-MoE; Lag-Llama Student-t; Toto-1.0 Student-T mixture; Chronos-T5 categorical). This is the cleanest CoDeC port. Refs: Moirai §3.1.3; Lag-Llama §4.3; Toto App. A.5.
2. **Discrete-bin to continuous density** (Chronos-T5, LLM forecasters): place a uniform density in each bin and add the change-of-variables term. Ref: LLMTime §3, "Continuous likelihoods": "we can easily adapt it to provide a continuous density by placing a uniform distribution in each bin." This also gives a principled fix for problem (1): when the scale s changes, the Jacobian term (−log s) must be included so that likelihoods under different scalings are comparable.
3. **Quantile / pinball loss ≈ CRPS** (Chronos-Bolt, Chronos-2, TiRex, TimesFM-2.5, Moirai-2.0): Δ_WQL = WQL(ctx) − WQL(no ctx). CRPS is a strictly proper score, so −CRPS can stand in for log-likelihood. Ref: Chronos §5.3: "being a weighted average of the quantile loss at different levels, WQL approximates (a weighted average of) the continuous ranked probability score (CRPS)" (citing Gneiting & Raftery 2007; Gasthaus et al. 2019). Caveat: CRPS has the units of the data, so normalize by a scale computed from the **target-only** history, identical in both conditions. Otherwise problem (1) returns.
4. **Density from quantiles**: interpolate the quantile function (piecewise linear or monotone spline) and take pdf = 1/Q′(τ) between knots. Tails need a parametric extension. Chronos-2's 21 levels, including 0.01 and 0.99, make this more viable than 9 levels. Ref: Gasthaus et al., 2019, *Probabilistic Forecasting with Spline Quantile Function RNNs*, AISTATS 2019 (PMLR 89): "we propose a flexible method for probabilistic modeling with conditional quantile functions using monotonic regression splines … learned by minimizing the continuous ranked probability score." Applying this as an MIA score is **not found in the literature (gap)**.
5. **Samples** (Sundial, Toto, Chronos-T5 sampling): sample CRPS / energy score, or a KDE log-density. Sundial's flow-matching head in principle admits an ODE likelihood. Not done in the literature (**gap / UNVERIFIED feasibility**).
6. **Point forecasters** (Timer-XL, Time-MoE, TimesFM-1/2):
   - Δ of MSE or MASE (loss-based MIA). Refs: Koren et al. 2024 (MSE/MASE features); Gupta et al. 2021 (regression MIA).
   - Gaussian residual likelihood: treat residuals as N(0, σ²), with σ estimated per series from no-context residuals. Equivalent to scaled MSE. Johansson et al. 2025 fit Gaussians to signals across shadow models (LiRA-style). Shadow models are infeasible at TSFM pretraining scale (TSFMAudit §1), but CoDeC's **self-reference** (model without context) plays the shadow model's role (CoDeC App. A.4: "it relies on a self-reference approach").
   - **Discrete "context moved the forecast toward or away from the truth" indicator**: the TS analogue of Lau et al. 2026's black-box LCS ("record whether the context changes the top-1 prediction"). Works with any point output.
7. **Reference-model differencing** (works for any output type): Δ_target − Δ_reference, where the reference is an architecturally identical model that has not seen the data. Available pairs: Chronos-2 vs **Chronos-2-synth** (released); Moirai vs GIFT-Eval-pretrained Moirai (release **UNVERIFIED**); TiRex-2 full vs per-benchmark zero-leakage checkpoint (release **UNVERIFIED**). Ref: TSFMAudit's reference debiasing; LBRM; Bertran et al., 2023, *Scalable MIAs via Quantile Regression*, arXiv 2307.03694 (single-model quantile regression on non-member score distributions instead of shadow models).

Practical CoDeC hygiene carried over from text: drop the first k target steps (CoDeC drops 10 tokens; ReCaLL's token-level analysis motivates this). Average over several random context draws (as in the *Structural CoT* application of CoDeC). Compare models on the same dataset rather than using absolute thresholds (CoDeC §3.5).

---

## 6. Gaps and thesis opportunities

1. **CoDeC through cross-series / group context: nobody has done it.** Searches (web, extended mode; Semantic Scholar citers of ReCaLL, CoDeC and Chronos-2) found no MIA or contamination detection that uses cross-series attention as the context perturbation. TSFMAudit, the only TSFM contamination-audit paper found, uses fine-tuning probes, and none of its baselines are context-based. Chronos-2's group attention fixes both TS problems by design: no temporal glue (S6) and per-series scaling (N2). The "shared source" grouping is officially supported (S7). Fore et al. (I8, I9) give a ready recipe for inference-time ablation (no cross-variate flow, uniform pooling, learned weighting) and warn that phase alignment matters.
2. **Chronos-2 vs Chronos-2-synth as a matched reference.** A released same-architecture model that has never seen real data. Test whether Δ(Chronos-2) − Δ(Chronos-2-synth) separates member datasets (Table 6 of Chronos-2) from fev-bench / Benchmark II non-members. This also controls for "context helps everyone" (A4 PRO-3) and for dataset difficulty (TSFMAudit's concern, B-A2).
3. **Exact-likelihood CoDeC with a native separator**: Moirai-1.x any-variate attention (variate-ID bias works as a learned separator) with mixture NLL, on LOTSA members vs GIFT-Eval-only non-members. GIFT-Eval's non-leaking Moirai would be the reference if its weights are public (**UNVERIFIED**).
4. **Fixing the univariate port**: (a) freeze the target-only scale (or add the Jacobian, per LLMTime); (b) drop the first k steps after the junction (CoDeC/ReCaLL practice); (c) a "neutral" separator (padding or NaN-masked gap) for models that support missing values. **Not tested anywhere**.
5. **Mechanism test**: does TS context parroting (I3, I4) play the role of induction heads in text (C7)? Concretely: is Δ < 0 for members driven by the model copying from the prefix instead of using its memorized continuation? No TS paper addresses this.
6. **Quantile/CRPS-based context-perturbation MIA**: no paper uses ΔCRPS or a quantile-derived density as a membership score (section 5, items 3–4).
7. **Non-member hygiene in TS**: indirect leakage through temporally overlapping correlated series (Meyer, B-A5) means "same-source, same-period" non-members are not clean. This may explain part of our swap AUC ≈ 0.5. Temporal-cutoff non-members (TimesFM-2.5 cutoffs; LLMTime App. B) are an option but bring the temporal-shift confound (Duan, Das et al.).

---

## 7. Deduplicated references (all opened unless marked)

1. Zawalski, M., Boubdir, M., Bałazy, K., Nushi, B., Ribalta, P. et al. (2026). *Detecting Data Contamination in LLMs via In-Context Learning* (CoDeC). ICLR 2026. arXiv 2510.27055. (local PDF + ICLR PDF title page)
2. Xie, R., Wang, J., Huang, R., Zhang, M., Ge, R., Pei, J., Gong, N. Z., Dhingra, B. (2024). *ReCaLL: Membership Inference via Relative Conditional Log-Likelihoods*. EMNLP 2024. arXiv 2406.15968. (local PDF)
3. Wang, C., Wang, Y., Hooi, B., Cai, Y., Peng, N., Chang, K.-W. (2024). *Con-ReCall: Detecting Pre-training Data in LLMs via Contrastive Decoding*. arXiv 2409.03363 (venue **UNVERIFIED**). (local PDF)
4. Zarzecki, W., Dubiński, J., Cygert, S. (2026). *The Reliability Gap in Benchmark Auditing: Distribution Shift and Scale as Failure Modes of Contamination Detection*. arXiv 2606.03305. (local PDF)
5. Lau, D. B., Pawlicki, F., Dubiński, J., Cygert, S. (2026). *Uncovering the Tells: Efficient Black-Box Audits for LLM Data Contamination*. arXiv 2611.30639.
6. Das, D., Zhang, J., Tramèr, F. (2024). *Blind Baselines Beat Membership Inference Attacks for Foundation Models*. DATA-FM @ ICLR 2025 / IEEE DLSP 2025. arXiv 2406.16201.
7. Duan, M. et al. (2024). *Do Membership Inference Attacks Work on Large Language Models?* COLM 2024. arXiv 2402.07841.
8. Faw, M., Sen, R., Zhou, Y., Das, A. (2025). *In-Context Fine-Tuning for Time-Series Foundation Models*. ICML 2025, PMLR 267:16355–16374. arXiv 2410.24087 (v1 author order: Das, Faw, Sen, Zhou). Plus Google Research blog "Time series foundation models can be few-shot learners".
9. Ansari, A. F. et al. (2025). *Chronos-2: From Univariate to Universal Forecasting*. arXiv 2510.15821. HF amazon/chronos-2 (+config.json), autogluon/chronos-2-synth.
10. Ansari, A. F. et al. (2024). *Chronos: Learning the Language of Time Series*. TMLR 2024 (per TSFMAudit reference list). arXiv 2403.07815. HF amazon/chronos-bolt-base (+config.json); GitHub amazon-science/chronos-forecasting.
11. Das, A., Kong, W., Sen, R., Zhou, Y. (2024). *A decoder-only foundation model for time-series forecasting* (TimesFM). arXiv 2310.10688 (ICML 2024 **UNVERIFIED**). GitHub google-research/timesfm; HF google/timesfm-2.5-200m-pytorch.
12. Woo, G. et al. (2024). *Unified Training of Universal Time Series Forecasting Transformers* (Moirai). arXiv 2402.02592 (ICML 2024 **UNVERIFIED**).
13. Liu, X. et al. (2024). *Moirai-MoE*. arXiv 2410.10469 (venue **UNVERIFIED**). HF Salesforce/moirai-moe-1.0-R-base.
14. *Moirai 2.0: When Less Is More for Time Series Forecasting* (2025). arXiv 2511.11698. HF Salesforce/moirai-2.0-R-small.
15. Auer, A. et al. (2025). *TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning*. NeurIPS 2025. arXiv 2505.23719. HF NX-AI/TiRex.
16. *TiRex-2: Generalizing TiRex to Multivariate Data and Streaming* (2026). arXiv 2607.01204. HF NX-AI/TiRex-2.
17. Cohen, B. et al. (2025). *This Time is Different: An Observability Perspective on Time Series Foundation Models* (Toto, BOOM). arXiv 2505.14766. HF Datadog/Toto-Open-Base-1.0; GitHub DataDog/toto.
18. Liu, Y. et al. (2025). *Sundial: A Family of Highly Capable Time Series Foundation Models*. arXiv 2502.00816 (ICML 2025 **UNVERIFIED**). HF thuml/sundial-base-128m.
19. Liu, Y. et al. (2024). *Timer-XL: Long-Context Transformers for Unified Time Series Forecasting*. arXiv 2410.04803 (venue **UNVERIFIED**). HF thuml/timer-base-84m.
20. Rasul, K. et al. (2023). *Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting*. arXiv 2310.08278.
21. Shi, X. et al. (2025). *Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts*. ICLR 2025. arXiv 2409.16040.
22. Gruver, N., Finzi, M., Qiu, S., Wilson, A. G. (2023). *Large Language Models Are Zero-Shot Time Series Forecasters* (LLMTime). NeurIPS 2023. arXiv 2310.07820.
23. Jin, M. et al. (2024). *Time-LLM: Time Series Forecasting by Reprogramming Large Language Models*. ICLR 2024. arXiv 2310.01728.
24. Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., Choo, J. (2022). *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift* (RevIN). ICLR 2022. (abstract via mlanthology.org)
25. Zhang, Y., Gilpin, W. (2025). *Zero-shot forecasting of chaotic systems*. ICLR 2025. arXiv 2409.15771.
26. Zhang, Y., Gilpin, W. (2026). *Context parroting: A simple but tough-to-beat baseline for foundation models in scientific machine learning*. ICLR 2026. arXiv 2505.11349.
27. Fore, M. et al. (Amazon) (2026). *Pooling Helps, Learned Weighting Hurts In-Context: Decomposing Group Attention*. arXiv 2610.01831 (workshop "Foundation Models for Temporal Systems").
28. Li, H., Xie, S. et al. (2026). *TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models*. arXiv 2605.26161. (local PDF)
29. Meyer, M., Kaltenpoth, S., Zalipski, K., Müller, O. (2025). *Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges*. arXiv 2510.13654.
30. Aksu, T. et al. (2024). *GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation*. arXiv 2410.10393 (venue **UNVERIFIED**).
31. Koren, N., Goldsteen, A., Amit, G., Farkash, A. (2024). *Membership Inference Attacks Against Time-Series Models*. ACML 2024 workshop, PMLR 260. arXiv 2407.02870.
32. Johansson, N., Olsson, T., Nilsson, D., Östman, J., Hoseini, F. (2025). *Privacy Risks in Time Series Forecasting: User- and Record-Level Membership Inference*. arXiv 2509.04169.
33. *A new membership inference attack that spots memorization in generative and predictive models: LBRM* (2025). arXiv 2505.03490.
34. Gupta, U., Stripelis, D., Lam, P. K., Thompson, P. M., Ambite, J. L., Ver Steeg, G. (2021). *Membership Inference Attacks on Deep Regression Models for Neuroimaging*. MIDL 2021. arXiv 2105.02866. (abstract only)
35. Bertran, M., Tang, S., Kearns, M., Morgenstern, J., Roth, A., Wu, Z. S. (2023). *Scalable Membership Inference Attacks via Quantile Regression*. arXiv 2307.03694. (abstract only)
36. Gasthaus, J. et al. (2019). *Probabilistic Forecasting with Spline Quantile Function RNNs*. AISTATS 2019, PMLR 89:1901–1910. (abstract only)
37. Carvalho, T., Cordy, M. (2026). *Privacy Vulnerabilities of Attention Layers in Tabular Foundation Models and Protection of High-Risk Queries*. arXiv 2606.26021. (abstract only)
38. Gneiting, T., Raftery, A. E. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. JASA. **Not opened**; cited via Chronos §5.3.
39. *Information-Theoretic Membership Inference for Granular Quantification of Memorization* (2026). **Not opened**; quoted only from a Semantic Scholar citation context.
