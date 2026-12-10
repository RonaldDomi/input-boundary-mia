# Literature notes: B1 (smoothing before CoDeC) and A1 (do better models give better MIA?)

Compiled 2026-12-02 for the codec-ts thesis (context-perturbation MIA on Chronos-T5).

**How each source was checked**
- **[FT]** = full text read from a local PDF (PDFKit extraction), or a PDF that the fetch tool cached automatically. Quotes are copied from that extracted text.
- **[HTML]** = arXiv HTML read through WebFetch with a targeted prompt. A small model does the extraction, so a quote can differ from the paper in small wording. Check it against the PDF before putting it in the thesis.
- **[ABS]** = only the abstract or landing page was read.
- **UNVERIFIED** = the claim was not confirmed in a source that was opened.

Venues marked "(venue: general knowledge)" were not shown on the page that was opened.

---

## Part 1: B1, smoothing the data before CoDeC

### Verdict
Smoothing the target series (the series being scored) is more likely to **shrink** the member/non-member gap than widen it. Confidence: **moderate–high**. The reasons are:
- Text MIA signals are tied to exact surface form.
- Perturbing a member makes it look like a non-member.
- Low-pass filtering the *input* lowers discriminability from the first filtering step on.
- On clean data, input filtering does not help TSFM accuracy.

Two variants have some support in the literature and are the fair ones to try:
1. Filter the *score or residual*, not the input.
2. Use a smoothed copy as a *neighbour or reference* (a perturbation direction), not as a replacement for the target.

Smoothing only the context prefix is untested anywhere. It is a plausible low-risk variant.

### Mechanism (how the literature frames it)
Perturbation MIAs (Mattern et al. 2023; our noisy-neighbour attack) and CoDeC both rely on the same idea. A member sits at a *sharp* local optimum of the model's likelihood around its exact values. Smoothing moves the target away from that optimum, so a smoothed member behaves like a "neighbour" or a non-member. Smoothing also makes *every* series easier to predict. That compresses the in-context gain Δ for members and non-members alike (TSFMAudit's difficulty confound). The literature only addresses this compression indirectly; the claim is my inference.

### PRO: arguments that smoothing or low-frequency focus could help

| # | Claim | Reference | Location | Quote (≤40 words) | Domain |
|---|---|---|---|---|---|
| P1 | High-frequency content adds variance to member and non-member scores alike. Filtering it **out of the distance or error computation** raises MIA AUC. | Lian, Cai, Li, Bao (2025/26), *Enhancing Membership Inference Attacks on Diffusion Models from a Frequency-Domain Perspective*, ICML (arXiv 2505.20955) [HTML] | Abstract; §4.3 (theory); results | "this deficiency leads to member data with more high-frequency content being misclassified as hold-out data" / "high-frequency components reduce the algorithm's attack capability" / MS-COCO: "AUC improved by 9.01%" | Vision (diffusion) |
| P1b | Important nuance for P1: the filter acts on **both prediction and target inside the distance**, not on the query alone. Gains are limited in the pre-training setting. | same | Method; limitations | filter on "ℱ(x_i,t) − ℱ(x_i,t^target)"; "our method exhibits limited efficacy in the pre-training setting" | Vision |
| P2 | Low-frequency structural components (trend, seasonality) of prediction vs truth are strong TS MIA features. They beat MSE-only attacks. | Koren, Goldsteen, Amit, Farkash (2025), *Membership Inference Attacks Against Time-Series Models*, ACML 2024, PMLR 260:319–334 (arXiv 2407.02870) [ABS + HTML] | Abstract; method; results | "we … introduce new features, focusing on the seasonality and trend components of the data … these new features enhance the effectiveness of MIAs in identifying membership" | TS (health; trained-from-scratch models) |
| P2b | Size of the gain: AUC +8.4% to +26.4% (EEG) and +3.0% to +24.6% (ECG) over MSE-only. Trend is fitted with a degree-4 polynomial, seasonality with a 2D-DFT, both applied to prediction and truth. | same [HTML] | Results | numbers as reported by the extraction; check against the paper | TS |
| P3 | Temporal aggregation strengthens some components and weakens others (noise). This improves forecast accuracy, especially at long horizons. So a coarser or smoothed scale can be an easier *forecasting* task. | Kourentzes, Petropoulos, Trapero (2014), *Improving forecasting by estimating time series structural components across multiple frequencies*, Int. J. Forecasting 30(2):291–302 [ABS] | Abstract | "temporal aggregation helps in strengthening or attenuating the signals of different time series components" | Classical forecasting |
| P4 | Under **heavy** synthetic noise, causal pre-filtering cuts TimesFM-2.5 zero-shot MAE by up to 17–22%. | stargirlg, *Causal Robust Filtering for Zero-Shot TSFMs under Heavy-Tailed Noise* (GitHub repo, not peer-reviewed) [README] | README "Key Findings" | "Once heavy-tailed corruption exceeds the estimated break-even regime, causal pre-filtering yields statistically significant reductions in Mean Absolute Error" | TSFM |
| P5 | TSFMs and other forecasters do worse on high-frequency, noisy, high-entropy data. A smoother signal is closer to what TSFMs do well. | Aksu et al. (2024), *GIFT-Eval* (arXiv 2410.10393) [HTML] | Results by frequency/domain | "higher frequency data, which often contains more noise and less discernible patterns, poses challenges that foundation models are less suited to address" | TSFM |
| P6 | TSFM accuracy falls as noise rises (lower SNR). | Datta Gupta (2025), *Evaluating Time Series Foundation Models on Noisy Periodic Time Series* (arXiv 2501.00889) [HTML] | Abstract/Conclusion | "Their forecasting abilities deteriorate with longer periods, higher noise levels, lower sampling rates and more complex shapes of the time series." | TSFM (synthetic) |
| P7 | Spectral bias: networks fit low frequencies first, and high frequencies need finely tuned parameters. One reading: generalisable structure is low-frequency, so memorisation-specific detail sits in high-frequency residue (*my inference*). | Rahaman et al. (2019), *On the Spectral Bias of Neural Networks*, ICML 2019 (arXiv 1806.08734) [ABS] | Abstract | "deep ReLU networks are biased towards low frequency functions" | Theory (function-space frequency, **not** temporal frequency of a series; see caveat below) |
| P8 | TS transformers have a low-frequency bias: they learn high-energy low-frequency components and overlook high-frequency ones. | Piao et al. (2024), *Fredformer*, KDD 2024 (arXiv 2406.09009) [ABS] | Abstract | "learn low-frequency features in the data and overlook high-frequency features, showing a frequency bias" | TS forecasting |
| P9 | Data augmentation only weakens MIA when the attacker ignores it. A model trained with augmentation leaks *through its invariance to the training-time augmentations*. If a transform resembles what the model saw in training, querying with it can *add* signal. | Choquette-Choo, Tramèr, Carlini, Papernot (2021), *Label-Only Membership Inference Attacks*, ICML 2021 (arXiv 2007.14321) [FT] | §6.1 "Training with Data Augmentation Exacerbates MI" | "the model now leaks additional membership information via its invariance to training-time augmentation" | Vision |
| P10 | CoDeC transfers contamination to cropped or augmented versions of a training set. In the text setting the score survives some transforms. | Zawalski et al. (2025), *Detecting Data Contamination in LLMs via In-Context Learning* (arXiv 2510.27055) [FT] | §3.3 "Contamination transfer"; App. A.3.2; Fig. 13 (crops, lowercase, whitespace, random letters 1–10%) | "Contamination scores remain high even when we randomly crop the evaluation data down to as little as 25% of the original content" | Text |

Caveat on P10: crops keep the *exact* tokens of the part that remains. Smoothing changes *every* value. The per-augmentation numbers in Fig. 13 are graphical only, and I could not read values for "random letters" from the extracted text.

### AGAINST: arguments that smoothing destroys the signal

| # | Claim | Reference | Location | Quote (≤40 words) | Domain |
|---|---|---|---|---|---|
| A1 | Even a **1-token edit** to a member makes the LOSS attack classify it as a non-member. Exact-match membership is fragile. | Duan, Suri, Mireshghallah, Min, Shi, Zettlemoyer, Tsvetkov, Choi, Evans, Hajishirzi (2024), *Do Membership Inference Attacks Work on Large Language Models?*, COLM 2024 (venue: general knowledge) (arXiv 2402.07841) [HTML] | §5 "Revisiting membership" | "These modified members have extremely low FPRs for edit distance as low as n=1, suggesting that these samples would be classified as non-members by the MIA" | Text |
| A2 | Low-pass filtering the **query input** does not beat a single confidence threshold. The member–non-member mean gap grows, but the spread grows faster. Membership is a whole-sample identity effect, not a band-limited one. | Zare, Shmamsinejadbabaki (2026), *Frequency-Domain Membership Inference Does Not Beat Confidence Thresholding: A Band-Resolved Analysis of Why* (arXiv 2610.24643, preprint) [ABS] | Abstract | "the spread grows faster, so discriminability falls from the first step onward" / "Membership is a whole-image identity effect rather than an accumulation of spectral energy in any band" | Vision (ResNet-18) |
| A3 | Perturbation MIAs work best with the **smallest** perturbation. One word replaced clearly beats several. Bigger changes erase the member's sharp advantage. Our finding that noisy neighbours work best at the lowest noise matches this. | Mattern, Mireshghallah, Jin, Schölkopf, Sachan, Berg-Kirkpatrick (2023), *Membership Inference Attacks against Language Models via Neighbourhood Comparison*, Findings of ACL 2023 [FT] | §4.3 "Number of Word Replacements"; Fig. 1 | "We find that replacing only one word clearly outperforms multiple replacements." | Text |
| A3b | The neighbour attack's premise: a member is "much more likely … than its neighbors". A smoothed member *is* a neighbour. | same [FT] | §2 | "if a sample is much more likely under the target model's distribution than its neighbors, we infer that this could only be a result of overfitting" | Text |
| A4 | Perturbation strength has a sweet spot. Too small changes nothing; too large hurts members and non-members alike. | Choquette-Choo et al. (2021) [FT] | §5 (perturbation-magnitude analysis) | "When the augmentations are too small or too large, the attack performs poorly because the augmentations have a similar effect on both train and test samples" | Vision |
| A5 | LLM memorisation is "predominantly syntactic rather than semantic". Detail-level surface form carries it. Heavier edits keep only ρ≈0.15–0.19 of an exact duplicate's effect. | Shilov, Meeus, de Montjoye (2024/25), *The Mosaic Memory of Large Language Models* (arXiv 2405.15523) [HTML] | Abstract; §3; Fig. 1 | "memorization to be predominantly syntactic rather than semantic" / "even heavily modified fuzzy duplicates – where 50% of tokens are replaced – still contribute as much as ρ=0.15−0.19 of an exact duplicate" | Text |
| A6 | Detectability falls as contamination moves from verbatim to paraphrase to surface-perturbed: 1.01 / 0.70 / 0.44 effect, 5 seeds. | Shihab, Akter, Sharma (2026), *When Is Benchmark Contamination Detectable? Information Limits and Power-Calibrated Audits* (arXiv 2608.07914, preprint) [HTML] | §6.4 | "exact (1.01±0.07), paraphrase (0.70±0.09), surface (0.44±0.04)" (as extracted) | Text (Pythia-160m injection) |
| A7 | CoDeC's own authors report that **artificial formatting changes reduce contamination scores even for training data**. Changing the representation of seen data breaks the signal. | Zawalski et al. (2025) [FT] | App. A.3.2 "Sensitivity to formatting variations" | "Artificial formatting changes (added labels, modified whitespace) reduce contamination scores even for training data." / "incorrect labels may break memorization patterns themselves" | Text |
| A8 | Smooth or seasonal series get low loss even when never seen. Static loss is confounded by predictability. A frequency-domain (FFT-of-residual, Min-K%-style) score **failed** on TSFMs (MCC ≤ 0.015). | Li, Xie, et al. (2026), *TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models* (arXiv 2605.26161) [FT, local] | §1 Intro; §5.2; Table 2; App. B.2 | "a smooth seasonal series may also yield loss far below the normal generalization level even when the model has never seen it before" / "The frequency baseline also fails to provide a stable signal" | TSFM |
| A9 | On clean or mildly noisy data, input filtering **hurts** TSFM zero-shot accuracy, because it truncates real signal peaks. It only helps above a high-noise break-even point. | stargirlg GitHub README (not peer-reviewed) [README] | "Key Findings" | "Unconditional Median–IQR clipping degrades zero-shot accuracy … by truncating legitimate signal peaks." | TSFM (TimesFM-2.5) |
| A9b | UNVERIFIED: a search snippet said FFT low-pass and Savitzky–Golay smoothing "consistently degraded zero-shot accuracy" for TimesFM-2.5 on ETTh1. I could not find this text in the README. Do not cite it. | – | – | – | – |
| A10 | Chronos already handles i.i.d. noise well: forecasts of pure Gaussian series match the true 80% interval. Denoising is not obviously needed for the model to "cope". | Ansari et al. (2024), *Chronos: Learning the Language of Time Series*, TMLR (venue: general knowledge) (arXiv 2403.07815) [HTML] | §5.7 Qualitative analysis | "Chronos generates plausible forecasts for such time series and the predicted 80% interval coincides with the ground truth 80% interval" | TSFM |
| A11 | Paraphrase robustness in text MIAs is not evidence of memorisation robustness. WikiMIA's member/non-member split is temporally shifted, so a signal that survives rewording may be distribution shift. The same risk applies if smoothed data still "works". | Duan et al. (2024) [HTML]; Maini et al. (2024), *LLM Dataset Inference*, NeurIPS 2024 (venue: general knowledge) (arXiv 2406.06443) [HTML] | Duan §4 (temporal shift); Maini §3 | Duan: "High MIA performance reported by prior work is likely because non-members are chosen from the same domain … but are temporally shifted" / Maini: MIAs "only distinguish between concepts across different temporal phases rather than verifying specific data membership" | Text |

### Mixed: paraphrase settings in text (relevant to the "near-duplicate" framing)
- **Shi et al. (2024), *Detecting Pretraining Data from Large Language Models*, ICLR 2024 (venue: general knowledge) (arXiv 2310.16789) [HTML], Table 1.** WikiMIA AUC changes from original to paraphrased. Min-K%: Pythia-2.8B 0.67→0.66, NeoX-20B 0.76→0.74, LLaMA-30B 0.74→0.73, LLaMA-65B 0.74→0.74, OPT-66B 0.71→0.69. Neighbour attack: NeoX 0.68→0.58, LLaMA-30B 0.71→0.62.
  - Reading: likelihood-type scores lose little under paraphrase, but the *neighbour (perturbation) attack loses more*. The member's "sharpness" advantage is what disappears. That advantage is the same mechanism as our noisy-neighbour attack and, arguably, CoDeC.
  - Caveat: WikiMIA has temporal shift (A11).
- **Zhang, Jingyang et al. (2025), *Min-K%++*, ICLR 2025 (arXiv 2404.02936) [HTML].** Paraphrased WikiMIA: LLaMA-13B 84.8%→82.7% (small drop).
- **Mozaffari & Marathe (2024), *Semantic MIA (SMIA)* (arXiv 2406.10218) [ABS].** Uses the model's responses to semantic perturbations as features: "AUC-ROC of 67.39% on Pythia-12B, compared to 58.90% by the second-best attack". Perturbations help when used as *probes* compared against the original, not as replacements.

### Citation-context findings (Semantic Scholar, `/citations?fields=contexts`)
- **CoDeC (arXiv 2510.27055), 10 citing papers.**
  - Lau, Pawlicki, Dubiński, Cygert (2026), *Uncovering the Tells* (arXiv 2611.30639) explains *why* CoDeC works: "this interference is instead consistent with the disruption of exact-match verbatim priors (Xie et al., 2024; Zawalski et al., 2026)". Also: "models gain little from conditioning on already-memorized data, whereas context sharply decreases entropy for unseen data".
  - Implication: the CoDeC signal is attributed to *exact-match priors*, which smoothing removes. AGAINST B1.
  - The same paper reports CoDeC at document level: AUC 0.856 and TPR@5%FPR 0.350, versus zlib 0.771. That is in line with our TS CoDeC AUC of 0.73–0.82.
- **Duan et al. (2402.07841), 100 contexts scanned.** The dominant reading is near-chance MIA at pretraining scale, explained by "massive datasets, near-one-epoch training, and fuzzy member/non-member boundaries". One 2026 entity-level MIA paper mentions "the near-member problem arising from paraphrased or semantically similar texts".
- **Lian et al. (2505.20955), 3 citing papers.**
  - A latent-diffusion paper cautions that "frequency-based analyses developed for data-domain diffusion models … may not directly transfer to latent-domain models". This matters for Chronos, which scores *quantised tokens* after mean scaling, not raw values.
  - A 2026 diffusion paper treats high-frequency detail as a *difficulty factor to calibrate*. That supports "calibrate, don't smooth".

### Gaps (thesis opportunities)
1. **No paper tests input smoothing for MIA on any sequence model or TSFM.** The only direct frequency-MIA evidence is from vision, and it conflicts (Lian: filter inside the error, helps; Zare: filter the input, hurts). A clean TS experiment would be new.
2. **No study of where (in frequency) TSFM memorisation lives.** Koren et al. show trend and seasonality features help MIA on small trained-from-scratch models. TSFMAudit's FFT-of-residual score failed on TSFMs. Nobody has tested band-wise CoDeC.
3. **Training-time augmentation as the probe.** Chronos was trained on TSMixup convex combinations of series (Chronos §4.1, [HTML]). By Choquette-Choo §6.1, the leak may be strongest under *training-like transforms* (mixups or rescaling), not smoothing. This is untested.
4. **Smoothing only the context (prefix) of CoDeC.** No literature covers it. It keeps the target exact, which A1, A3, A5 and A7 say is essential. It changes only how informative the context is.

### Concrete implications: which smoothing variant is a fair test
Order of preference, with the prediction from the literature:

1. **Keep the target raw; smooth only the in-context examples (prefix).** Fair, because the scored values are still exactly what the model trained on. It tests whether a denoised context gives non-members a bigger ICL gain. Predicted: neutral to small gain. It is the safest variant. Report it as an ablation of the context, not as "smoothing the data".
2. **Smoothed copy as a perturbation neighbour.** Score = log p(raw target) − log p(smoothed target), or the CoDeC Δ on raw vs smoothed. This is the Mattern/Choquette-Choo logic: low-pass neighbours instead of additive-noise neighbours. Use *mild* smoothing (A3, A4 sweet spot) and sweep the strength as we already do for noise σ. Predicted: comparable to noisy neighbours (0.63–0.67), best at the weakest smoothing.
3. **Raw input; filter the score, not the data** (Lian-style).
   - Aggregate per-timestep Δ_t over windows.
   - Or compute CoDeC on a low-pass component of the *residual or forecast*, e.g. Koren-style trend/seasonality fits of prediction vs truth.
   - Caveat: TSFMAudit's FFT-of-residual Min-K% failed, so test it against that baseline.
4. **Smooth both context and target.** Least fair as a *membership* test. The smoothed member is no longer a training sample (A1, A5, A7), and smoothing makes all series easier (A8), which compresses Δ. Predicted: AUC falls toward chance as smoothing strength rises. If AUC *does not* fall, check for distribution-shift artefacts (A11) before claiming success.

**Controls for any variant:**
- Apply the identical filter to members and non-members.
- Report forecast skill (WQL/MASE) before and after, so "easier task" can be separated from "better membership signal".
- Report per-dataset AUC. Smoothing will affect high-frequency datasets most (GIFT-Eval's noisy domains).

**Calibration alternative (keeps raw data), supported by the literature:**
- Difficulty calibration: Watson et al. 2022, *On the Importance of Difficulty Calibration in MIAs*, ICLR 2022 (venue: general knowledge), arXiv 2111.08440 [ABS]. They note non-members "often erroneously predicted as members".
- Reference debiasing as in TSFMAudit (reference models of similar architecture with no exposure).
- Frequency or divergence calibration in the spirit of DC-PDD: Zhang, W. et al. 2024, EMNLP 2024, arXiv 2409.14781 [ABS].
- A TS predictability normaliser (zlib-like): e.g. divide Δ by the target's intrinsic predictability under a seasonal-naive or ETS baseline.

**Chronos-specific caveat (own reasoning, not from literature):** Chronos mean-scales each series and quantises it into bins over [-15s, 15s] (Chronos §5.7, [HTML]). Smoothing cuts token-to-token jitter, pushing the log-likelihood toward a ceiling. That shrinks the room Δ has to differ between members and non-members.

---

## Part 2: A1 (capability), do better models give better MIA?

### Verdict
**Partly supported, but "better" has to be pinned down. Confidence: moderate.**
- **Capacity:** larger models within a family memorise more, and per-sample MIA AUC rises modestly with size (text: consistent evidence). Our Chronos-T5 trend (0.73→0.82) fits this.
- **CoDeC score levels:** in CoDeC and in the Reliability-Gap audit, these *fall* with size. Split-level separation does not improve and can even invert (OLMo 2 GSM8K).
- **TSFMs:** "bigger" does not reliably mean "better forecaster" (GIFT-Eval, Moirai, Chronos-2 small). Longer or extra context helps only up to a point.

So the thesis should not claim that "better models → better MIA" holds in general. It should test whether *forecast skill* or *ICL gain* predicts AUC, beyond parameter count.

### PRO: larger or better models are more detectable

| # | Claim | Reference | Location | Quote (≤40 words) | Domain |
|---|---|---|---|---|---|
| C1 | MIA AUC rises with Pythia size (e.g. reference attack on Wikipedia, .515 at 160M to .579 at 12B), though it stays mostly below 0.6. | Duan et al. 2024 [HTML] | §3.1 Main results | "MIA performance tends to increase with the target model size (Table 1, Figure 1), in agreement with prior work." | Text |
| C2 | Detection AUC rises with LLaMA size, explained by memorisation. | Shi et al. 2024 [HTML] | §5 / Fig. 2(a) | "the AUC score of the methods rises with increasing model size … This is likely because larger models have more parameters and thus are more likely to memorize the pretraining data." | Text |
| C3 | Dataset-inference p-values concentrate below threshold as size grows. | Maini, Jia, Papernot, Dziedzic (2024), *LLM Dataset Inference: Did you train on my dataset?* (arXiv 2406.06443) [HTML] | Fig. 6b analysis | "as the size of the model increases, the p-value distribution concentrates below the threshold of 0.10" / "memorization by LLMs increases as their parameter size increases, which provides a stronger signal" | Text |
| C4 | Memorisation grows log-linearly with model capacity, duplication count, and prompt context length. | Carlini, Ippolito, Jagielski, Lee, Tramèr, Zhang (2023), *Quantifying Memorization Across Neural Language Models*, ICLR 2023 (venue: general knowledge) (arXiv 2202.07646) [ABS] | Abstract | "memorization in LMs is more prevalent than previously believed and will likely get worse as models continues to scale" | Text |
| C5 | Larger LMs memorise faster and forget less. | Tirumala, Markosyan, Zettlemoyer, Aghajanyan (2022), *Memorization Without Overfitting*, NeurIPS 2022 (venue: general knowledge) (arXiv 2205.10770) [ABS] | Abstract | "larger language models memorize training data faster across all settings" | Text |
| C6 | Min-K%++ relative gain grows with Pythia size on MIMIR: −0.2% at 160M to +2.8% at 12B. | Zhang, Jingyang et al. (2025), Min-K%++, ICLR 2025 [HTML] | §5.2 | "Min-K%++'s relative AUROC w.r.t. the powerful Min-K% is {–0.2%, +0.5%, +1.1%, +1.8%, +2.8%} on Pythia model with {160M, 1.4B, 2.8B, 6.9B, 12B}" | Text |
| C7 | With a planted dose of contamination, the 1B model shows large effects only at high duplication. *Capacity limits how much exposure turns into behaviour.* | Zhang & Stadie (2026), *Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted Scores* (arXiv 2608.02985) [FT, local] | App. E.4 "Robustness across scale and tokens" (Hubble suite) | "1B-500B shows large effects only at high duplication (lower capacity limits usable extraction)" | Text |
| C8 | In TS, the higher-capacity forecaster is the most MIA-vulnerable: PatchTST (~3M parameters) most susceptible, DLinear (~800 parameters) most resilient. | Koren et al. 2025 (ACML) [HTML] | Results | as extracted: "PatchTST was most susceptible overall (3M parameters), while DLinear proved most resilient (800 parameters)" (paraphrase-level; check against the paper) | TS |
| C9 | Larger Chronos *is* a better forecaster (training loss and downstream metrics improve with size), so for Chronos-T5, size and capability move together. | Ansari et al. 2024 (Chronos) [HTML] | §5.6 "Model size" | "the training loss improves with the model capacity … it improves with the model size for both in-domain and zero-shot benchmarks" | TSFM |
| C10 | CoDeC separation improves with more context. This is a capability lever, assuming the model uses the context. | Zawalski et al. 2025 [FT] | §3.4 "Context Size" | "Larger contexts yield clearer separation between seen and unseen data but also increase computational cost" | Text |
| C11 | TSFMs benefit from longer context up to a limit: Chronos up to 1024; Moirai up to thousands of steps; Chronos-2 from 2048 to 8192. Chronos-2's cross-series ICL helps most where own context is short. | Chronos §5.6 [HTML]; Woo et al. (2024), *Moirai*, ICML 2024 (venue: general knowledge) (arXiv 2402.02592) [HTML]; Ansari et al. (2025), *Chronos-2* (arXiv 2510.15821) [HTML] | Chronos §5.6; Moirai Fig. 5; Chronos-2 §5.2, §5.4 | Chronos: "improvements on both in-domain and zero-shot metrics as context length increases up to 1024" / Chronos-2: "ICL provides improvements in skill score on univariate tasks … especially strong on Chronos Benchmark II, which contains many tasks with short contexts" | TSFM |

### AGAINST, or caveats

| # | Claim | Reference | Location | Quote (≤40 words) | Domain |
|---|---|---|---|---|---|
| D1 | CoDeC scores **fall** with model size. The authors read this as larger models relying less on memorisation. | Zawalski et al. 2025 [FT] | §3.6; App. A.3.2 "Larger models use less memorization"; App. C.7 | "larger models within families show slightly lower CoDeC scores. This trend intensifies at larger scales." / "The largest models generally achieve very low contamination scores" | Text |
| D2 | In an independent audit, CoDeC scores on OLMo 2 **decrease with size**, and training splits do not score higher than test splits. Separation does not improve with scale. GSM8K is a known post-training member: train 0.86/0.56/0.17 vs test 0.87/0.92/0.76 for 1B/7B/13B, so it is inverted at 7B and 13B. | Zarzecki, Dubiński, Cygert (2026), *The Reliability Gap in Benchmark Auditing: Distribution Shift and Scale as Failure Modes of Contamination Detection* (arXiv 2606.03305v2) [FT, local] | §5.2 Findings; Fig. 2 caption; Table 10 (App. B) | "Instead, the scores decrease with model size" / Fig. 2: "We can observe trend between model sizes, however training splits do not have higher scores." | Text |
| D3 | On near-IID splits (Pile train vs test, limited data), CoDeC flags both splits at every Pythia size (0.4B to 6.9B). Scale does not resolve split-level membership. | same [FT] | §5.1; §5.5; Table 1; Table 9 (e.g. Europarl train .92/.94/.96/.97 vs test .96/.97/.97/.98) | "CoDeC assigns high contamination scores to both splits when distributions are similar … indicating sensitivity to distributional overlap rather than precise membership." | Text |
| D4 | The same audit's overall conclusion: CoDeC is a coarse, comparative provenance indicator. | same [FT] | §5.5; §7 | "CoDeC is therefore best interpreted as a coarse contamination indicator rather than a precise split-level detector." | Text |
| D5 | CoDeC authors warn that scores reflect general learning capacity, so references should be matched in size and architecture. In other words, capability is a *confounder*, not only an amplifier. | Zawalski et al. 2025 [FT] | App. A.5.2 | "Choosing reference models of similar size and architecture further helps ensure that differences in scores point to contamination rather than general learning capacity." | Text |
| D6 | Capability can mimic leakage: models legitimately know more near their training cutoff. A control model that is too weak overstates contamination (the "weak-control trap"). | Zhang & Stadie 2026 [FT, local] | Abstract; §5.2 | "Models legitimately know more about times near their cutoff, so recency mimics leakage" / "a control too weak to express recency overstates B" | Text (forecasting QA) |
| D7 | The TSFM scaling law is not consistent. Bigger does not reliably mean better. | GIFT-Eval [HTML] | Results discussion | "GIFT-Eval does not consistently support this conclusion. It only holds in the energy domain or univariate forecasting when only considering ranking metrics" | TSFM |
| D8 | Moirai-Large is less consistent than Moirai-Base. | Woo et al. 2024 (Moirai) [HTML] | Long-sequence results | "the large model is less consistent, with slightly weaker but competitive results" / "The relationship between performance and model size is tenuous in this setting" | TSFM |
| D9 | Chronos-2 small (28M) is within about 1 point of base. Little capability gain from size. | Chronos-2 [HTML] | §5.4 | "its skill score lags the base model by as little as 1% points, while offering nearly 2× faster inference" | TSFM |
| D10 | Longer context saturates or hurts beyond ~1024 for Chronos. TimesFM needs context tuned at inference time. | Chronos §5.6 [HTML]; Das et al. (2024), *TimesFM*, ICML 2024 (venue: general knowledge) (arXiv 2310.10688) [HTML] | Chronos §5.6; TimesFM App. A.1 | Chronos: "increasing the context length further tends to saturate or worsen the performance, which may partly be due to … not … enough high-frequency datasets" | TSFM |
| D11 | Zero-shot TSFMs can lose to simple baselines on noisy or erratic data (cloud workloads; high-entropy transport; high-frequency series). Where the model has no real skill, the ICL contrast CoDeC needs may be weak. (The last sentence is my inference.) | Toner et al. (2025), *Performance of Zero-Shot Time Series Foundation Models on Cloud Data*, ICLR 2025 ICBINB workshop (arXiv 2502.12944) [ABS]; GIFT-Eval [HTML] | Abstract; GIFT-Eval domain results | Toner: "many well-known FMs fail to generate meaningful or accurate zero-shot forecasts" / GIFT-Eval: "foundation models may struggle with time series possessing such characteristics" | TSFM |
| D12 | Larger TSFMs are *more* fragile to small input perturbations under gradient attacks. "Better" models are not uniformly more stable. This matters for perturbation-based MIA. | Zhang, Jiawen et al. (2025), *Are Time-Series Foundation Models Deployment-Ready? A Systematic Study of Adversarial Robustness* (arXiv 2505.19397) [HTML] | App. E.9 | "Larger models tend to be more vulnerable to gradient-based attacks." | TSFM |
| D13 | Per-sample MIA on large pretrained models is near chance overall. Gains with size are small in absolute terms. | Duan et al. 2024 [HTML] | §3.1 | "No single MIA or target model demonstrates attack AUC above 0.6, with the exception of Github domain" (as extracted) | Text |

### Citation-context findings
- **CoDeC citers.** The Temporal Leakage paper puts CoDeC among "perturbation-based black-box probes" and says detection "establish[es] that contamination exists, not what it is worth". The Reliability Gap paper: CoDeC "provides a valuable coarse-grained signal". Several 2026 applied papers (PolERo, Structural CoT, Shijing translation) use only the 0.8 threshold. None of them reports CoDeC scaling with model quality. **Gap:** no follow-up checks CoDeC AUC against benchmark accuracy.
- **Duan citers** repeat the "scale reduces MIA" narrative (large data, one epoch, fuzzy boundaries) more often than the "MIA grows with model size" result. Both are true at once: more parameters help MIA, but more data and fewer epochs hurt it.

### Gaps and implications for A1
1. **Separate capacity from skill from ICL gain.** For each Chronos-T5 size (and, if possible, Chronos-Bolt or Chronos-2 sizes), plot:
   - CoDeC AUC against forecast skill (WQL/MASE) on the *same* member and non-member series;
   - CoDeC AUC against the **non-member ICL gain** (the mean Δ on non-members). CoDeC's signal needs context to help non-members.

   If AUC tracks ICL gain more than parameter count, "better models → better MIA" becomes "models that use context better → better MIA". That claim is sharper and testable.
2. **Expect level and separation to diverge.** CoDeC and the Reliability Gap show score *levels* falling with size while our AUC rises. Report both (fraction Δ<0 for members and non-members separately), not only AUC.
3. **Watch the near-IID trap (Reliability Gap D2/D3).** If non-members are held-out windows of the *same* series or dataset, scale may not help, and scores may flag both groups. Report AUC separately for (a) entirely unseen datasets and (b) unseen windows of seen datasets.
4. **Context length as a capability knob.** Chronos gains up to about 1024 and then saturates (C11, D10), and CoDeC separation grows with context size (C10). A sweep over context length (pieces × length) checks whether a "better-used context" raises AUC.
   - Note the memory "next jobs scope": context-length and more-pieces runs are deferred. List this as future work, not an immediate run.
5. **No TSFM paper links forecast skill to MIA or contamination detectability.** TSFMAudit uses fine-tuning dynamics plus reference debiasing; I found no scale analysis in my greps. This would be a clear novelty claim.

---

## Caveats on interpreting cross-domain analogies
- Spectral bias (Rahaman) is about frequency *in input space of the learned function*, not about the temporal frequency content of a series. Using it as "memorisation lives in high-frequency detail" is an analogy, not a result. Fredformer (P8) is the closest TS-native evidence, and it concerns forecasting accuracy, not membership.
- Vision frequency-MIA papers (P1, A2) use pixel-space models. Chronos scores quantised tokens after mean scaling. The latent-diffusion citer of Lian explicitly warns about this kind of transfer.

---

## Reference list (deduplicated)
1. Ansari, A. F. et al. (2024). *Chronos: Learning the Language of Time Series*. TMLR (venue: general knowledge). arXiv:2403.07815. [HTML]
2. Ansari, A. F. et al. (2025). *Chronos-2: From Univariate to Universal Forecasting*. arXiv:2510.15821. Title: general knowledge; content [HTML].
3. Aksu, T. et al. (2024). *GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation*. arXiv:2410.10393. Venue UNVERIFIED. [HTML]
4. Arpit, D. et al. (2017). *A Closer Look at Memorization in Deep Networks*. ICML 2017. arXiv:1706.05394. [ABS] (background only)
5. Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., Zhang, C. (2023). *Quantifying Memorization Across Neural Language Models*. ICLR 2023 (venue: general knowledge). arXiv:2202.07646. [ABS]
6. Choquette-Choo, C. A., Tramèr, F., Carlini, N., Papernot, N. (2021). *Label-Only Membership Inference Attacks*. ICML 2021. arXiv:2007.14321. [FT]
7. Das, A., Kong, W., Sen, R., Zhou, Y. (2024). *A Decoder-Only Foundation Model for Time-Series Forecasting* (TimesFM). ICML 2024 (venue: general knowledge). arXiv:2310.10688. [HTML]
8. Datta Gupta, S. (2025). *Evaluating Time Series Foundation Models on Noisy Periodic Time Series*. arXiv:2501.00889. [HTML]
9. Duan, M. et al. (2024). *Do Membership Inference Attacks Work on Large Language Models?* COLM 2024 (venue: general knowledge). arXiv:2402.07841. [HTML]
10. Kaya, Y., Dumitras, T. (2021). *When Does Data Augmentation Help With Membership Inference Attacks?* ICML 2021, PMLR 139. [ABS] ("applying augmentation to increase the model's utility does not mitigate the risk")
11. Koren, N., Goldsteen, A., Amit, G., Farkash, A. (2025). *Membership Inference Attacks Against Time-Series Models*. ACML 2024, PMLR 260:319–334. arXiv:2407.02870. [ABS + HTML]
12. Kourentzes, N., Petropoulos, F., Trapero, J. R. (2014). *Improving forecasting by estimating time series structural components across multiple frequencies*. Int. J. Forecasting 30(2):291–302. [ABS]
13. Lau, D. B., Pawlicki, F., Dubiński, J., Cygert, S. (2026). *Uncovering the Tells: Efficient Black-Box Audits for LLM Data Contamination*. arXiv:2611.30639. [ABS + citation contexts]
14. Li, H., Xie, S., et al. (2026). *TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models*. arXiv:2605.26161. [FT, local]
15. Lian, P., Cai, Y., Li, S., Bao, B. (2025). *Enhancing Membership Inference Attacks on Diffusion Models from a Frequency-Domain Perspective*. ICML (per arXiv page/notes). arXiv:2505.20955. [HTML]
16. Maini, P., Jia, H., Papernot, N., Dziedzic, A. (2024). *LLM Dataset Inference: Did you train on my dataset?* NeurIPS 2024 (venue: general knowledge). arXiv:2406.06443. [HTML]
17. Mattern, J., Mireshghallah, F., Jin, Z., Schölkopf, B., Sachan, M., Berg-Kirkpatrick, T. (2023). *Membership Inference Attacks against Language Models via Neighbourhood Comparison*. Findings of ACL 2023. arXiv:2305.18462. [FT]
18. Mozaffari, H., Marathe, V. J. (2024). *Semantic Membership Inference Attack against Large Language Models*. arXiv:2406.10218. [ABS]
19. Piao, X., Chen, Z., Murayama, T., Matsubara, Y., Sakurai, Y. (2024). *Fredformer: Frequency Debiased Transformer for Time Series Forecasting*. KDD 2024. arXiv:2406.09009. [ABS]
20. Rahaman, N. et al. (2019). *On the Spectral Bias of Neural Networks*. ICML 2019. arXiv:1806.08734. [ABS]
21. Shi, W. et al. (2024). *Detecting Pretraining Data from Large Language Models* (Min-K% Prob, WikiMIA). ICLR 2024 (venue: general knowledge). arXiv:2310.16789. [HTML]
22. Shihab, I. F., Akter, S., Sharma, A. (2026). *When Is Benchmark Contamination Detectable? Information Limits and Power-Calibrated Audits*. arXiv:2608.07914. [HTML]
23. Shilov, I., Meeus, M., de Montjoye, Y.-A. (2024/2025). *The Mosaic Memory of Large Language Models*. arXiv:2405.15523. [HTML]
24. stargirlg (2026?). *Causal Robust Filtering for Zero-Shot Time-Series Foundation Models under Heavy-Tailed Noise*. GitHub: github.com/stargirlg/ts-robustness-benchmark. Not peer-reviewed. [README]
25. Tirumala, K., Markosyan, A. H., Zettlemoyer, L., Aghajanyan, A. (2022). *Memorization Without Overfitting*. NeurIPS 2022 (venue: general knowledge). arXiv:2205.10770. [ABS]
26. Toner, W., Lee, T. L., Joosen, A., Singh, R., Asenov, M. (2025). *Performance of Zero-Shot Time Series Foundation Models on Cloud Data*. ICLR 2025 ICBINB workshop. arXiv:2502.12944. [ABS]
27. Watson, L., Guo, C., Cormode, G., Sablayrolles, A. (2022). *On the Importance of Difficulty Calibration in Membership Inference Attacks*. ICLR 2022 (venue: general knowledge). arXiv:2111.08440. [ABS]
28. Woo, G. et al. (2024). *Unified Training of Universal Time Series Forecasting Transformers* (Moirai). ICML 2024 (venue: general knowledge). arXiv:2402.02592. [HTML]
29. Zare, M., Shmamsinejadbabaki, P. (2026). *Frequency-Domain Membership Inference Does Not Beat Confidence Thresholding: A Band-Resolved Analysis of Why*. arXiv:2610.24643. [ABS]
30. Zarzecki, W., Dubiński, J., Cygert, S. (2026). *The Reliability Gap in Benchmark Auditing: Distribution Shift and Scale as Failure Modes of Contamination Detection*. arXiv:2606.03305v2. [FT, local]
31. Zawalski, M., Boubdir, M., Bałazy, K., Nushi, B., Ribalta, P. (2025). *Detecting Data Contamination in LLMs via In-Context Learning* (CoDeC). arXiv:2510.27055. [FT, local]
32. Zhang, Jiawen et al. (2025). *Are Time-Series Foundation Models Deployment-Ready? A Systematic Study of Adversarial Robustness Across Domains*. arXiv:2505.19397. [HTML]
33. Zhang, Jingyang et al. (2025). *Min-K%++: Improved Baseline for Detecting Pre-Training Data from LLMs*. ICLR 2025. arXiv:2404.02936. [HTML]
34. Zhang, W., Zhang, R., Guo, J., de Rijke, M., Fan, Y., Cheng, X. (2024). *Pretraining Data Detection for LLMs: A Divergence-based Calibration Method* (DC-PDD). EMNLP 2024. arXiv:2409.14781. [ABS]
35. Zhang, Z., Stadie, B. C. (2026). *Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted Scores*. arXiv:2608.02985. [FT, local]
36. Zeng, A., Chen, M., Zhang, L., Xu, Q. (2023). *Are Transformers Effective for Time Series Forecasting?* arXiv:2205.13504. [ABS] Opened, but not used for any claim; the decomposition detail is not verified in what was read.
37. Ahuja, R. et al. (2026). *Retrieval Mechanisms Surpass Long-Context Scaling in Time Series Forecasting*. arXiv:2605.08217. [HTML] Weak relevance: about PatchTST, not TSFMs. Reports error rising with context, e.g. "PatchTST accuracy drops by 68% when context grows from 720 to 3,000 tokens". Use only as a side note.
