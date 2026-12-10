# Literature notes: hypothesis A1, question C, difficulty calibration

Date: 2026-12-02. Every quote below was read in the full text (arXiv HTML / ar5iv / local PDF via PDFKit) unless marked otherwise.
Markers: **[TS]** time series, **[TXT]** text/LLM, **[GEN]** general ML / vision / tabular.
"Our results" = codec-ts Chronos-T5 numbers from the brief (CoDeC dataset-level AUC 0.73/0.76/0.79/0.82 mini→large; loss/Min-K%/zlib 0.44–0.53; Min-K%++ 0.56–0.70; noisy-neighbour 0.63–0.67; member↔non-member prefix swap ≈ 0.5).

Short reference keys are used in the text; the full list is at the end.

---

## 0. Most important findings (read this first)

1. **The "noise drowns the membership signal" reframing is well supported**, in text and TS. Several papers say this in close to these words. Mattern 2023 is the clearest: intrinsic sample complexity "largely outweighs" the overfitting effect. Watson 2022, Maini 2024, TSFMAudit 2026 and Lau 2026 make the same point. The closest theory is Yeom 2018, Thm 3, which models train and test errors as Gaussian.
2. **"Loss AUC ≈ chance ⇒ no generalization gap" is not a valid inference.** In a controlled OLMo-2 study (Banaei 2026), a real per-document membership effect gives reference-free AUC within 0.07 of chance. The same documents reach AUC 0.767 once the right reference is subtracted. Long 2018, Yeom 2018 and Johansson 2025 [TS] also show attacks succeeding on models that generalize well.
3. **"Better models → stronger MIA" is contested.** Model size raises MIA AUC in text (Duan 2024; Carlini 2021). Our own CoDeC AUC also rises with size. But the CoDeC authors and Zarzecki 2026 report that CoDeC *scores* fall with model size, and Hayes 2025 finds a non-monotonic size effect. The training regime matters more than model quality: epochs, dataset size, deduplication and augmentation (Duan 2024; Hayes 2025). Chronos uses TSMixup, which its authors say alleviates memorization, and is under-trained ("can potentially be improved by training them for longer").
4. **Difficulty calibration works only when the reference is closely matched.** It works with shadow/reference models trained on the same distribution (Watson 2022; LiRA 2022; Banaei 2026: a retrained-seed reference recovers 92% of the counterfactual AUC advantage). It works poorly with weak or mismatched references:
   - Duan 2024 (reference choice "largely empirical"); Mattern 2023 ("highly fragile").
   - **TSFMAudit 2026 [TS]: a LiRA-style loss ratio with an ETS-type "Stat" reference gives MCC ≈ 0 on 6 TSFMs.**
   - Johansson 2025 [TS]: offline LiRA, which calibrates only against OUT references, is at chance (AUC 0.44–0.56).
   - **This is the strongest warning against our "ETS / seasonal-naive reference" plan.**
5. **Our seen/unseen datasets are different datasets, so dataset predictability confounds the score.** Blind-baseline and IID critiques show that differences between member and non-member *sets* can create or hide MIA signal. The main ones are Das 2024, Meeus 2025, Maini 2024 and Duan 2024. Zarzecki 2026 shows LLM DI false positives because splits "differ in difficulty". Even 2026 and Yang 2026 formalise the problem. A model-free "blind" classifier of seen vs unseen datasets is a cheap and necessary control.
6. **CoDeC is already a self-calibrated (difference) score.** The CoDeC paper calls it a "self-reference approach", and Lau 2026 argues context-shift metrics play a calibrating role. This plausibly explains why CoDeC works (0.73–0.82) where loss fails (≈0.5). An external reference should therefore be applied to the *context gain*, i.e. compared across models as CoDeC's "best practices" recommend, not only to the raw loss.

---

## 1. Hypothesis A1

> "Time-series forecasting is hard to begin with; the bottleneck is the models, not the framework. With better models the framework could achieve more."
> Our reframing: most of a series' log-likelihood is irreducible (aleatoric) noise, so the memorized part is drowned; plain loss AUC ≈ chance suggests no generalization gap.

**Verdict: MIXED (moderate confidence).** The literature splits A1 into three claims:

| Part of A1 | Verdict |
|---|---|
| (a) Noise / intrinsic difficulty swamps the membership signal in raw likelihood | **Supported** (high confidence) |
| (b) "Bottleneck is the models; better models → more" | **Mixed.** Size often helps MIA, but the dominant drivers are training regime and generalization. Better forecasting (better generalization) can *shrink* the gap. |
| (c) "Loss AUC ≈ chance ⇒ no generalization gap" | **Contradicted.** A gap can exist and still be invisible to an uncalibrated loss threshold. |

### 1.1 PRO arguments

**P1. Intrinsic difficulty outweighs the overfitting effect in raw likelihood.** [TXT]
- Mattern et al. 2023, *MIA against Language Models via Neighbourhood Comparison*, Findings of ACL 2023, arXiv:2305.18462. Section 1 (Introduction):
  > "certain samples such as repetitive or very simple short sentences are naturally assigned higher probabilities than others ... and the influence of this aspect on the obtained model score largely outweighs the influence of a model's tendency to overfit its training samples"

**P2. Easy non-members and hard members get the same uncalibrated score.** [GEN]
- Watson et al. 2022, *On the Importance of Difficulty Calibration in MIAs*, ICLR 2022, arXiv:2111.08440. Section 3:
  > "prior works on score-based membership inference attack are very unreliable for separating easy-to-predict non-members from hard-to-predict members since both can attain a high membership score."
- Section 1:
  > "a non-member sample may have a high membership score simply because it is over-represented in the data distribution."

**P3. A global loss threshold assumes all examples are on the same scale.** [GEN]
- Carlini et al. 2022 (LiRA), *MIAs From First Principles*, IEEE S&P 2022, arXiv:2112.03570. Section IV-B ("Memorization and per-example hardness"):
  > "this attack implicitly assumes that the losses of all examples are a priori on an equal scale"
- Same section:
  > "a global threshold on the observed loss cannot distinguish between the different scenarios in Figure 3. The only confident assessment that such an attack can make is that examples with high loss are non-members."

**P4. Perplexity-only attacks flag predictable sequences that were never trained on.** [TXT]
- Maini et al. 2024, *LLM Dataset Inference*, NeurIPS 2024, arXiv:2406.06443. Section 2.1 (Metrics for LLM MI):
  > "MIAs based solely on perplexity suffer from many false positives, where simple and predictable sequences that never occur in the training set can be labeled as members."
- Carlini et al. 2021, *Extracting Training Data from LLMs*, USENIX Security 2021, arXiv:2012.07805. Section 4.3 (Initial extraction results):
  > "our baseline membership inference strategy suffers from a large number of false positives, i.e., content that is assigned high likelihood but is not memorized."
- The same paper notes (Section 2.1): "As a result, GPT-2 does not overfit".

**P5. The same argument, made explicitly for time series.** [TS]
- Li et al. 2026, *TSFMAudit*, arXiv:2605.26161 (local PDF), Section 1:
  > "a smooth seasonal series may also yield loss far below the normal generalization level even when the model has never seen it before, making static loss or perplexity-style criteria unreliable"
- Section 2:
  > "many datasets are intrinsically easy to predict: smooth trends or strong seasonality can produce low error even without prior exposure, so static low loss alone is not a valid proxy for contamination"
- Empirically, on 6 TSFMs including Chronos and 137 datasets (Table 2), Raw Loss reaches MCC 0.044 and Bal.Acc 0.528. Section 5.2: "static-loss baselines and LiRA-inspired ratios are weak detectors". This matches our chance-level loss AUC.

**P6. Recent text work says the same about the loss / Min-K% family.** [TXT]
- Lau et al. 2026, *Uncovering the Tells*, arXiv:2611.30639. Discussion:
  > "Uncalibrated likelihood scores such as Loss and Min-K% conflate memorization with the intrinsic predictability of text, which zlib partially corrects by normalizing against compression entropy"

**P7. Formal version: with Gaussian errors, advantage depends only on the ratio of test to train error spread.** [GEN, regression]
- Yeom et al. 2018, *Privacy Risk in ML: Analyzing the Connection to Overfitting*, IEEE CSF 2018, arXiv:1709.01604. Section 3.2, Theorem 3:
  > "we use the ratio σ_D/σ_S to measure generalization error ... this advantage is 0 when σ_S=σ_D and approaches 1 as σ_D/σ_S→∞."
- **Our derivation, not a claim of the paper.** Write the error variances as σ_S² = σ_noise² + a (train) and σ_D² = σ_noise² + b (test), where a < b is the memorized reduction. As σ_noise grows, σ_D/σ_S → 1 and the advantage → 0. This is the formal core of the A1 reframing.

**P8. Under the right reference, a membership effect exists although reference-free attacks are at chance.** [TXT, controlled]
- Banaei et al. 2026, *From Training Exposure to Membership Evidence: A Controlled Study of OLMo 2*, arXiv:2610.41732. Section 1 / V-B:
  > "pooled reference-free area under the ROC curve (AUC) stays within 0.07 of chance ... Using the exact counterfactual, the reference ratio achieves an AUC of 0.767"
- Section on challenges (C2):
  > "MI must isolate training inclusion from intrinsic document difficulty [23, 24] and domain-level likelihood shifts induced by training on related data."

**P9. Most TS predictability limits come from the data, not the model.** [TS]
- Goerg 2013, *Forecastable Component Analysis*, ICML 2013, arXiv:1205.4591. Section 3:
  > "a flat spectrum should indicate the least predictable sequence. And indeed, a flat spectrum corresponds to white noise, which is unpredictable by definition (using linear predictors)."
- Pennekamp et al. 2019, *The intrinsic predictability of ecological time series and its potential to guide forecasting*, Ecological Monographs 89(2):e01359. Abstract (read via the bioRxiv page; the exact wording comes from a WebFetch summary):
  > permutation entropy is "a model-free, information-theoretic measure of the complexity of a time series"
  - Intrinsic predictability gives "a model-free baseline of forecasting proficiency against which modeling efforts can be evaluated".
  - The paper links permutation entropy to forecast error. It frames the question as whether proficiency is limited by the data or by the model (paraphrase).

**P10. TSFMs struggle on high-entropy, low-predictability data and on noisy financial returns.** [TS]
- Aksu et al. 2024, *GIFT-Eval*, arXiv:2410.10393. Section 4 (results by domain):
  > "the Transport domain features datasets with the highest entropy and lowest trend components, which are less predictable ... This pattern suggests that foundation models may struggle with time series possessing such characteristics."
- Rahimikia et al. 2025, *Re(Visiting) TSFMs in Finance*, arXiv:2511.18578. Section 1:
  > "off-the-shelf pre-trained TSFMs perform weakly in zero-shot forecasting of daily excess returns, underperforming strong ensemble models such as CatBoost and LightGBM."
- The same paper: "For both Chronos and TimesFM families, their performance gradually improves as the larger model and wider window size are used". This supports "better/bigger model → more structure captured".

**P11. Bigger models are more attackable (in text) and memorize more.** [TXT]
- Duan et al. 2024, *Do MIAs Work on LLMs?*, COLM 2024, arXiv:2402.07841. Section 3.1:
  > "MIA performance tends to increase with the target model size ... This is likely because larger models are more prone to overfitting the training data"
- Carlini et al. 2021, Section 1: "we find that larger models are more vulnerable than smaller models."
- Rahimikia 2025 [TS]: performance improves with Chronos/TimesFM size.
- Our CoDeC AUC also rises 0.73→0.82 with Chronos size. This is the supporting side of A1(b).

**P12. Leakage helps most where the outcome is surprising and is invisible on easy items.** [TXT, LLM event forecasting]
- Zhang & Stadie 2026, *Temporal Leakage in LLM Backtesting*, TMLR 2026, arXiv:2608.02985 (local PDF). Section 4:
  > "leakage concentrates: it is large only where the outcome was surprising (high b0) and absorbed (high w), and vanishes on easy or obscure questions, so an 'average leakage rate' is the wrong audit object."
- Same section: "detecting w>0 requires controlling difficulty, skill, recency, and overconfidence simultaneously".
- Domain is LLM forecasting of events, not numeric TS, but the logic transfers.

### 1.2 AGAINST arguments

**A1. Overfitting is sufficient but not necessary. A small gap does not mean no MIA.** [GEN]
- Yeom 2018, Section 1:
  > "Our results illustrate that overfitting is a sufficient condition for membership vulnerability ... However, it is not a necessary condition (Theorem 4)."
- Long et al. 2018, *Understanding MIs on Well-Generalized Learning Models*, arXiv:1802.04889 (venue not verified). Section 1:
  > "even a well-generalized model still cannot prevent MIA, whenever some of its training instances have unique impacts on the learning model."

**A2. Time-series forecasters are vulnerable "despite early stopping and good generalization".** [TS]
- Johansson et al. 2025, *Privacy Risks in Time Series Forecasting: User- and Record-Level MI*, arXiv:2509.04169v2. Section VIII:
  > "these models are vulnerable, particularly under user-level threat models, despite early stopping and good generalization."
- Section VII-A: "early stopping effectively prevents overfitting".
- Record-level LiRA-online AUC (Table IV): 0.81 on TUH-EEG / N-HiTS and 0.67 on ELD electricity / N-HiTS.
- So a near-zero gap at the *average* level coexists with real per-example leakage. This contradicts A1(c).

**A3. TSFMs do memorize: leakage boosts benchmark scores.** [TS]
- Aksu 2024 (GIFT-Eval), Appendix F.2:
  > "data leakage from training sets can boost performance on the corresponding test sets, with this effect becoming more pronounced as prediction length increases. This finding highlights the capacity of foundation models to memorize training data"
- This concerns Moirai at the dataset level. It contradicts "no generalization gap" for at least one TSFM family.

**A4. Bigger is not reliably more vulnerable; CoDeC scores fall with size.** [TXT]
- Zawalski et al. 2025 (CoDeC), arXiv:2510.27055 (local PDF). Appendix A (p. 15):
  > "Larger models possess greater capacity for genuine knowledge acquisition, reducing overfitting to individual datapoints."
- Section 3.6: "The largest models generally achieve very low contamination scores".
- Zarzecki et al. 2026, *The Reliability Gap in Benchmark Auditing*, ECML PKDD 2026, arXiv:2606.03305 (local PDF). Section 5.2, on OLMo 2: "Instead, the scores decrease with model size".
- Hayes et al. 2025, *Exploring the limits of strong MIAs on LLMs*, NeurIPS 2025, arXiv:2505.18773. Section 1:
  > "Our results on Chinchilla-optimal models (trained for 1 epoch) exhibit a non-monotonic relationship between model size and MIA vulnerability: larger models are not necessarily more at risk"
- **Note:** our rising AUC (an AUC, not the CoDeC fraction) is not the same quantity as their falling scores. Report both the CoDeC score and the AUC per size.

**A5. The bottleneck is the training regime (epochs, data size, deduplication), not forecasting quality.** [TXT]
- Duan 2024, Abstract: poor MIA performance "can be attributed to (1) the combination of a large dataset and few training iterations, and (2) an inherently fuzzy boundary between members and non-members."
- Hayes 2025, Section 1:
  > "we are only able to achieve impressive results (i.e., AUC≥0.7) when diverging from typical training conditions—specifically, by training for multiple epochs ... and varying training dataset sizes"
- Hayes 2025, Section 4.1: the baseline 1-epoch model gives "AUC=0.620 with LiRA" even with many references.
- **Chronos-specific [TS].** Ansari et al. 2024, *Chronos*, TMLR, arXiv:2403.07815.
  - Section 3 (TSMixup): Mixup "alleviates issues such as memorization and overfitting in deep learning models".
  - Section 5.6: "performance of the larger models (Base and Large) can potentially be improved by training them for longer."
  - So Chronos is augmented and under-trained. A weak signal is expected from the training recipe, independent of how "good" the forecaster is.

**A6. Generalization reduces leakage; "better" forecasting can mean *less* signal.** [GEN]
- Shokri et al. 2017, *MIAs against ML Models*, IEEE S&P 2017, arXiv:1610.05820. Section VII:
  > "Success of membership inference is directly related to the (1) generalizability of the target model and (2) diversity of its training data."
- Yeom 2018, Theorem 2: with 0-1 loss, membership advantage equals the generalization error. A model that generalizes better (has a smaller gap) is less attackable by the threshold adversary.

**A7. Noise is not intrinsically protective; atypical samples are the *most* vulnerable when a model fits them.** [GEN]
- LiRA 2022, Section IV-B: "some examples ('outliers') have an outsized effect on the learned model when inserted into a training dataset" (citing Feldman & Zhang). Also: "An example can be an outlier but easy to fit".
- Watson 2022, Section 4.3 (ablation on DP models): "vulnerable images were often atypical samples from their respective classes."
- **Implication:** noise drowns the signal only when the model does *not* memorize the noise. Under multi-epoch training, unique noise realisations become the signal. A1(a) is therefore a statement about the Chronos training regime, not about time series in general.

**A8. The membership effect may be real but tiny per example even with ideal references.** [TXT]
- Banaei 2026: with the exact counterfactual the AUC is 0.767, "but its true-positive rate (TPR) at pooled 1% FPR is only 3.8%".
- Hayes 2025, Section 1: "many per-sample decisions are statistically indistinguishable from a coin flip".
- A better attack cannot recover more than the model memorized.

### 1.3 Citation-context findings (Semantic Scholar)

**Duan 2024** (270 citing papers scanned). Nearly all supporting citations repeat the "large data + ~1 epoch + fuzzy boundary" explanation.
- *Learning the Signature of Memorization* (2026, arXiv:2604.03199): "Duan et al. [2024] showed existing methods achieve near-random performance, likely due to weak per-example memorization from large datasets and few epochs."
- *MIAs on Tokenizers of LLMs* (2025, arXiv:2510.05699): "as models increase in size and are trained on larger datasets over fewer epochs, the overfitting signal for individual samples decreases, resulting in reduced MIA performance on LLMs".
- *Causal Evaluation of MIAs* (2026, arXiv:2602.02819): "causal correction largely removes the signal, indicating little true memorization, consistent with prior work on MIAs for pretrained LLMs".
- No citing paper found that contradicts Duan's near-chance finding for IID single-epoch pretraining. The closest qualification is Hayes 2025: strong attacks with references beat chance (AUC ≈ 0.62 at 1 epoch).
- **The only TS-forecasting paper citing Duan** is Johansson 2025: "their implications for time series forecasting models remain largely unexplored."

**Yeom 2018** (sample of citing contexts).
- Kaya et al. 2020, *On the Effectiveness of Regularization Against MIAs*, arXiv:2006.05336. Quote taken from the S2 context only; full text not opened: "the connection between the generalization gap and the vulnerability to MIAs might not be as clear as previously thought".
- Hisamoto et al. 2019, *MIAs on Seq2Seq Models*, arXiv:1904.05506. S2 context: "overfitting by Alice is a sufficient but not necessary condition for privacy leakage."

**CoDeC** (13 citing papers).
- Zarzecki 2026 is the main contesting citation: "CoDeC provides a valuable coarse-grained signal—effectively separating pre-training sources from held-out tasks in aggregate."
- Lau 2026 supports the mechanism: "models gain little from conditioning on already-memorized data, whereas context sharply decreases entropy for unseen data".

---

## 2. Question C

> "Can we establish a rule that a model with some accuracy can show learning from the prefix?"
> Our reframing: MIA success depends on the generalization gap relative to noise; test by stratifying datasets by predictability.

**Verdict:**

| Version | Verdict |
|---|---|
| Original ("accuracy threshold") | **Contradicted** (moderate-high confidence). No paper finds a forecast-accuracy threshold for MIA. Accuracy is not the relevant variable. |
| Reframed ("gap relative to noise, plus data distinctiveness / exposure") | **Supported** in theory, with partial empirical support. **Untested** for TSFMs: no paper stratifies MIA by series predictability. |

### 2.1 PRO arguments (for the reframed rule)

**C-P1. Closed-form rule for the Gaussian-error case.** [GEN, regression]
- Yeom 2018, Theorem 3 (see P7). The threshold adversary's advantage is a known erf-function of σ_D/σ_S. It is zero at a ratio of 1 and increases monotonically.
- This is the closest thing to "a rule". **It is about the train/test error-spread ratio, not accuracy.**

**C-P2. Vulnerability follows a power law in data per class.** [GEN, vision transfer]
- Tobaben et al. 2025, *Impact of Dataset Properties on MI Vulnerability of Deep Transfer Learning*, NeurIPS 2025, arXiv:2402.06674. Section 1:
  > "the vulnerability of non-DP models when measured as the attacker advantage at a fixed false positive rate reduces according to a simple power law as the number of examples per class increases."
- This shows that a quantitative "rule" exists in terms of *data properties* (shots), not accuracy.

**C-P3. More distinctive (less shared) temporal structure → more leakage.** [TS]
- Johansson 2025, Section VII-B:
  > "EEG signals are highly individual-specific, whereas electricity usage, though also carrying identifiable patterns, is less distinctive due to overlapping daily routines and shared household behaviors."
- Same section: "forecasting models naturally adapt to stable user-specific temporal structure when it is present."
- Johansson 2025, Section VII-C: "Longer horizons generally yield higher record-level TPRs". Larger populations reduce leakage.
- Koren et al. 2024, *MIAs Against Time-Series Models*, ACML 2024 (PMLR 260), arXiv:2407.02870. Section 7:
  > "there is a significant likelihood that the model will precisely estimate the series' Seasonality and Trend of its training data, providing a strategic advantage in MIAs."
  - Trend and seasonality residual features improve attack AUC by "3% to 26%".
  - DLinear (fewest parameters) is "the least vulnerable".

**C-P4. CoDeC needs shared structure between context and target; diverse/noisy datasets push unseen scores up.** [TXT]
- CoDeC 2025, Section 3.5:
  > "(ii) the dataset consists of extremely diverse samples, so in-context examples act like random noise. Hence, to separate dataset effects from true memorization, scores should be compared across multiple models on the same dataset."
- Appendix A: unseen-dataset scores range from "0% to 60%, depending on dataset characteristics".
- For TS this means low-predictability datasets give little context gain even when unseen. This compresses the member/non-member gap, which is exactly the interaction that stratification would test.

**C-P5. Leakage effect scales with surprise.** [TXT]
- Zhang & Stadie 2026 (P12): leakage is large only on surprising outcomes and "vanishes on easy" questions.
- Prediction for TS: membership signal (log-lik gain from memorization) is largest on hard-to-forecast, structured windows. It is smallest on trivially seasonal windows (nothing to gain) and on white-noise windows (nothing memorizable unless the noise itself is memorized).

**C-P6. Standard tools exist to measure predictability.** [TS]
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (3rd ed., OTexts), Ch. 4, "Other features":
  > "A series which has strong trend and seasonality (and so is easy to forecast) will have entropy close to 0. A series that is very noisy (and so is difficult to forecast) will have entropy close to 1."
- GIFT-Eval, Appendix B:
  > "A lower spectral entropy indicates a higher signal-to-noise ratio, meaning the time series has more predictable patterns and is easier to forecast."
- Goerg 2013: Ω (forecastability) = 1 − normalized spectral entropy (Definition 3.1).
- Pennekamp 2019: permutation entropy.

### 2.2 AGAINST arguments

**C-A1. The gap→vulnerability link holds only within a model type.** [GEN]
- Shokri 2017, Section VI-G:
  > "The more overfitted a model, the more it leaks—but only for models of the same type ... Therefore, overfitting is not the only factor that causes a model to be vulnerable to membership inference."
- Kaya 2020 (S2 context only): the link "might not be as clear as previously thought".

**C-A2. Average-case metrics hide per-example structure; any accuracy-level rule averages over the wrong unit.** [GEN/TXT]
- LiRA 2022, Section III-B: balanced accuracy / AUC are average-case metrics, "but this is not what matters in security".
- Zhang & Stadie 2026: "an 'average leakage rate' is the wrong audit object."
- Hayes 2025: even at an aggregate AUC > 0.5, per-sample decisions often behave like coin flips.

**C-A3. Exposure frequency is confounded with predictability in some TSFM corpora.** [TS]
- Feng et al. 2025, *Kairos*, arXiv:2509.25826. Appendix (data):
  > "Tier 1 comprises datasets characterized by pronounced periodicity and trends with low noise."
- Sampling assigns "a higher likelihood of selection to datasets with greater predictability."
- If a TSFM over-samples predictable datasets, a predictability–MIA correlation may reflect **dose**, not noise. Banaei 2026 finds the effect "scales nearly linearly with exposure count". Stratification must therefore control exposure where documented.
- For Chronos: whether per-dataset sampling weights correlate with predictability is **UNVERIFIED**. Check the Chronos training config.

**C-A4. The interaction may be non-monotone.** [TXT]
- Yeom 2018, Section 4.1, for *attribute* inference: advantage arises "only when [influence] and [noise] are in balance". This is the attribute case, so it is only an analogy.
- Zhang & Stadie: leakage vanishes on both "easy or obscure" questions.
- Expect an inverted-U across predictability strata, not a clean monotone rule.

### 2.3 Citation-context findings
- No S2 citation context links MIA success to time-series predictability or forecastability. The keyword filters "time series", "forecast", "noise" and "regression" were run over the Watson, Duan and Yeom citation lists.
- Among Watson's 215 citers, the only TS-adjacent hit is *The privacy cost of fine-grained electrical consumption data* (2025). That context is about privacy value, not difficulty.

---

## 3. Difficulty calibration / reference models as the fix

> Proposed fix: score = model log-prob − reference log-prob, with the reference being a simple forecaster (ETS, seasonal naive) or a reference model.

**Verdict: MIXED (moderate confidence).**
- **Supported in principle** and in every setting with a *closely matched* reference (shadow models of the same recipe and data distribution).
- **Weakly supported or contradicted for cheap or mismatched references.** The only TSFM test of an ETS-type reference (TSFMAudit) is negative.
- Expect self-calibration (Min-K%++-style) and cross-model comparison of context gains to be more robust than ETS subtraction. A retrained small Chronos without the target datasets would be the strong option, but it is expensive.

### 3.1 PRO arguments

**D-P1. Calibration significantly reduces FPR and improves AUC.** [GEN]
- Watson 2022, Section 1:
  > "difficulty calibration drastically improves this trade-off compared to uncalibrated attacks, by up to 0.10 AUC on common ML benchmarks."
- Section 4.2: even with data augmentation, "calibration still improves both the AUC and accuracy of loss and gradient norm based attacks most of the time". Relevant because Chronos uses TSMixup.

**D-P2. Per-example hardness is the key ingredient at low FPR.** [GEN]
- LiRA 2022, Section VI (ablation): without per-example thresholds the loss attack "can only be marginally improved"; adding them gives "about one-order-of-magnitude better than chance".
- Section V-C: "per-example hardness-calibrated attacks reach a significantly better true-positive rate at low false-positive rates".

**D-P3. Any "surprise" measure can serve as the reference, not only another neural model.** [TXT]
- Carlini 2021, Section 5.2 ("Comparing to zlib Compression"):
  > "It is not necessary that we compare to another neural LM; any technique that quantifies some notion of 'surprise' for a given sequence can be useful."
- This is the direct precedent for using ETS or seasonal naive as a time-series "zlib".

**D-P4. A close reference recovers most of the effect.** [TXT, controlled]
- Banaei 2026, Section 1:
  > "A reference trained with another seed recovers 92% of the counterfactual's AUC advantage over chance, whereas reference-free attacks stay within 0.07 of chance"
- Section V-C: "Differencing against the pre-stage-2 checkpoint lifts AUC from 0.519 to 0.603". Even a weak reference helps somewhat.

**D-P5. Self-calibration with target-model statistics works (Min-K%++).** [TXT]
- Zhang et al. 2025, *Min-K%++*, ICLR 2025 (spotlight), arXiv:2404.02936. Section 4, "Interpretation 2: A calibration perspective":
  > "Min-K%++ can be seen as a calibrating method, too ... instead of using some external references (e.g., an extra LLM), we leverage the statistics that can be readily computed with the target model only."
- **Our Min-K%++ (0.56–0.70) beats loss (≈0.5).** This is direct evidence in our setting that normalising by the model's own predictive spread (≈ aleatoric uncertainty per token) recovers signal.

**D-P6. CoDeC/ReCaLL are themselves self-referencing.** [TXT]
- CoDeC 2025, Appendix A:
  > "CoDeC relies on a self-reference approach. Instead of using external data for calibration, CoDeC uses the model own predictions as the baseline."
- Lau 2026: their context-shift metric "may play an analogous calibrating role, as each position is compared against its own unconditioned prediction."

**D-P7. Reference-model calibration works for time-series models.** [TS]
- Taleb et al. 2025, *LBRM*, arXiv:2505.03490, on TS imputation. Abstract: "without fine-tuning, the AUROC improved by approximately 40%" (relative), by comparing the target's loss to a reference model's.
- Johansson 2025, Table IV: *online* LiRA (per-example IN/OUT calibration) reaches 0.67–0.82 record-level AUC on forecasters, where the Ensemble (uncalibrated classifier) attack is ≈ 0.50–0.55.
- TSFMAudit 2026, Section 5.3: reference-based debiasing of *adaptation dynamics* improves MCC from 0.032 to 0.125: "reference models provide a debiasing effect".

**D-P8. Cheap neighbour-based calibration is competitive with realistic references.** [TXT]
- Mattern 2023, Section 1: neighbourhood attacks "outperform LiRAs with more realistic assumptions about the quality of accessible data by up to 100%".
- Our noisy-neighbour result (0.63–0.67 on base/large) is consistent with this.

### 3.2 AGAINST arguments

**D-A1. In TSFMs, a static loss ratio against an ETS-type reference does not work.** [TS] **(Most direct evidence.)**
- TSFMAudit 2026, Table 2: "LiRA Ratio (Stat)" (zero-probe loss ratio ℓ0/ℓ0^(r), where Stat "aggregates predictions from methods such as ETS") gives MCC −0.001 and Bal.Acc 0.492. Other references (scratch CNN or Transformer, VisionTS) are also ≈ 0.
- Section 5.2:
  > "contamination in TSFMs cannot be reliably identified from pre-probe loss alone, nor from a simple reference loss ratio."
- **Caveats:**
  - Dataset-level, MSE on z-normalized windows, FP-0 thresholding, MCC metric (AUROC per method only in their appendix).
  - Labels are proxy labels from documentation.
  - Not the log-likelihood setting. It is still a negative prior for our plan.

**D-A2. Reference choice is fragile and largely empirical.** [TXT]
- Duan 2024, Section 3.1:
  > "In general, we find choosing the right reference model for a target LLM challenging and largely empirical. A reference model should be trained on the data that is same-distribution but largely disjoint from the training data of the target model."
- Mattern 2023, Abstract: reference-based attacks "are highly fragile in relation to the data distribution used to train reference models."
- Watson 2022, Section 3: reference models need a "shadow dataset drawn from the same data distribution as the training set". An ETS fitted per series is not a model of the TSFM's training distribution. It calibrates *series predictability* but not *what a TSFM of this capacity would find easy*.

**D-A3. Offline (OUT-only) calibration collapses for time-series forecasters under distribution differences.** [TS]
- Johansson 2025, Table IV: LiRA-Offline AUC 0.44–0.56 vs LiRA-Online 0.64–0.82.
- Section VII-B:
  > "This gap is substantially larger than what has been reported for other data modalities ... suggesting that membership inference in time series forecasting may be particularly sensitive to distributional shifts."
- A reference that has never seen data like the target can be as bad as no reference.

**D-A4. Calibration adds its own errors; high-loss non-members can be pushed up.** [GEN/TXT]
- He et al. 2024, *Is Difficulty Calibration All We Need?* (RAPID), ACM CCS 2024, arXiv:2409.00426. Section 1:
  > "We have observed that some non-members, which could have been correctly classified, are inadvertently misclassified after difficulty calibration"
- RAPID combines the raw and calibrated scores: the raw score gives "reliable non-membership evidence". **Practical takeaway: keep the raw score as a second feature, do not just subtract.**

**D-A5. Without enough references, strong attacks degrade toward chance.** [GEN]
- Zarifzadeh et al. 2024, *Low-Cost High-Power MIAs* (RMIA), ICML 2024, arXiv:2312.03262. Section 1: "Under a practical computation budget, (Carlini et al., 2022) verges on random guessing".
- Watson 2022, Section 4.3: "Using more reference models and training reference models with a higher shadow dataset size strictly improve performance at a cost of more computation."

**D-A6. Calibration cannot fix a set-level confound.** [TXT/GEN] (Our seen and unseen datasets are different datasets.)
- Das et al. 2024/25, *Blind Baselines Beat MIAs for Foundation Models*, DATA-FM @ ICLR 2025 / IEEE DLSP 2025, arXiv:2406.16201. Section 1:
  > "we cannot rule out that they are (poorly) inferring membership based on data features, without extracting any actual membership leakage from the model."
- Meeus et al. 2025, *SoK: MIAs on LLMs are Rushing Nowhere*, SaTML 2025, arXiv:2406.17975. Section IV-B: "a fundamental assumption in membership inference, i.e. the members and non-members are IID, does not hold".
- Ye et al. 2022, *Enhanced MIAs*, ACM CCS 2022, arXiv:2111.09679. Framework section:
  > "we might overestimate the privacy loss (by making the attack accuracy dependent on a distinct prior knowledge, e.g. all members are red and all non-members are blue)"
- Zarzecki 2026, Section 5.5: "These splits may differ in difficulty or construction, leading to the test capturing such differences rather than training exposure."
- Even et al. 2026, *Causal Evaluation of MIAs*, arXiv:2602.02819, Abstract: "zero-run evaluations are additionally confounded by distribution shift between member and non-member evaluation data."
- Yang et al. 2026, *Shift-aware score transport*, arXiv:2610.31549 (Honkela group). Proposes correcting scores for OOD non-members by transporting score–covariate relations. **A candidate method for our cross-dataset setting.**

**D-A7. Self-calibrated CoDeC is still only coarse at fine granularity.** [TXT]
- Zarzecki 2026, Section 5.5:
  > "CoDeC is therefore best interpreted as a coarse contamination indicator rather than a precise split-level detector."
- Section 5.1: "CoDeC assigns high contamination scores to both splits when distributions are similar."
- This is consistent with our member↔non-member prefix swap giving ≈ 0.5.

### 3.3 Citation-context findings (Watson 2022: 215 citing papers)

Supporting and extending:
- *JUMP* (2026, arXiv:2607.16207): reference attacks "reduce the confounding effect of intrinsic example difficulty (Watson et al., 2022; Carlini et al., 2022; Zarifzadeh et al., 2024)."
- *On the Evidentiary Limits of MI for Copyright Auditing* (2026, arXiv:2601.12937): "membership scores are sensitive to the intrinsic difficulty of the input text (Watson et al., 2022; Carlini et al., 2022) and to the model's generalization behavior."
- *Frequency-Calibrated MIAs on Medical Image Diffusion Models* (2025, arXiv:2506.14919): calibrates "inherent image difficulty" in a selected frequency band. **A modality analogue of a spectral (frequency-domain) calibration for TS.**
- *MIAs on Sequence Models* (Rossi, Aerni, Zhang, Tramèr; DLSP 2025 best paper; arXiv:2506.05126):
  - Citation context: uncalibrated attacks "cannot reliably distinguish easy-to-predict non-members and hard-to-predict members".
  - Their own point (Section 1): standard MIAs treat "all sequence elements as independent—an assumption that is clearly wrong". This is directly relevant to autoregressive TS tokens.

Contesting or qualifying:
- *Benchmarking Empirical Privacy Protection for Adaptations of LLMs* (2026, arXiv:2606.09401): "the effectiveness of MIAs quickly drops off when we move to more realistic scenarios, such as using a pretrained model as a shadow model or having no shadow models available at all."
- *Towards Label-Only MIA against Pre-trained LLMs* (2025, arXiv:2502.18943): when attacking pretraining, "the adversary cannot carefully craft a reference model similar to the target model to estimate sample hardness".
- *Is Difficulty Calibration All We Need?* (He et al. 2024): see D-A4.

---

## 4. Gaps: what nobody has tested for time series (thesis opportunities)

1. **MIA vs series predictability.** No paper stratifies membership / contamination signal by spectral entropy, permutation entropy, Goerg Ω, or seasonal-naive skill for any TS model, foundation or not. Johansson 2025 and Koren 2024 compare datasets (EEG vs electricity; EEG vs ECG) but never measure predictability.
2. **Context-perturbation MIA (CoDeC / ReCaLL / Con-ReCall) on TSFMs.** TSFMAudit tests loss, LiRA-ratio, a Min-K%-style FFT score and fine-tuning dynamics, but not in-context methods. Ours appears to be the first.
3. **Model-size scaling of MIA on a TSFM family.** Only our Chronos-T5 sweep exists. This also bears on the contradictory text results (Duan: up; CoDeC / Zarzecki: scores down; Hayes: non-monotone).
4. **Statistical-forecaster references in likelihood units.** TSFMAudit tested an ETS-type reference only as a dataset-level MSE ratio (negative result). No one has tested a per-window, per-token log-likelihood calibration with a probabilistic ETS / ARIMA reference, or a calibration of the CoDeC *context gain* against a reference model's context gain.
5. **Blind baselines for TS contamination benchmarks.** No one has checked whether seen/unseen TS datasets can be separated by model-free features (frequency, length, entropy, domain). This is the TS analogue of Das 2024 and Meeus 2025.
6. **Theory.** No result links the aleatoric-noise fraction of a probabilistic forecaster's NLL to MIA advantage. Yeom 2018, Theorem 3, Gaussian, is the starting point and extends naturally to "gap / noise".
7. **Within-sequence correlation in TS MIAs.** Rossi 2025 shows that modelling token covariance helps LLM / image sequence MIAs. Not tried for TS tokens, where autocorrelation is strong.

---

## 5. Concrete implications for our next experiment

1. **Run a blind baseline first (cheap; decides how to read everything else).**
   - Train a logistic regression or small GBM on model-free per-dataset features to predict seen vs unseen. Features: spectral entropy, Ω, permutation entropy, seasonal-naive and ETS in-sample skill, frequency, length, scale-free variance measures.
   - If blind AUC ≈ CoDeC AUC (0.73–0.82), the CoDeC result may be predictability or domain confounding. Report CoDeC *conditional on* these features, as in Das 2024 and Meeus 2025.
2. **Stratify (tests C).**
   - Compute per-window and per-dataset spectral entropy (fpp3 `feat_spectral` / Goerg Ω) and seasonal-naive / ETS predictive NLL.
   - Report AUC of each score within predictability tertiles, or fit `score ~ member * predictability`.
   - Prediction from the literature: little signal in both the most predictable stratum (nothing to memorize) and the least predictable stratum (noise not memorized under Chronos' recipe). The largest signal is in the middle: an inverted-U (Zhang & Stadie; Yeom attribute case).
   - Check whether Chronos' dataset sampling weights correlate with predictability (exposure confound, C-A3).
3. **Calibration options, ranked by expected robustness from the literature.**
   - (a) **Self-calibration:** Min-K%++-style per-token z-scoring, already 0.56–0.70. Also try it on the CoDeC delta itself, normalising each token's context gain by the token's predictive std.
   - (b) **Cross-model comparison of context gain:** Δ_Chronos − Δ_reference-TSFM on the same windows. This follows CoDeC's own "best practices" and TSFMAudit's ratio features. Ideally the reference is a TSFM with documented non-overlapping pretraining, e.g. VisionTS or a GIFT-Eval-pretrain-only Moirai. Corpus overlap must be checked against Meyer 2025's lineage table.
   - (c) **Statistical "zlib" reference:** ETS / seasonal naive. Expect a weak result (TSFMAudit D-A1; Johansson D-A3).
     - If tried, compare in *matching units*: Chronos gives a categorical probability over scaled bins, so convert it to a density by dividing by bin width in the scaled space, or compare both on CRPS / quantile loss. Use the same mean-scaling.
     - Keep the raw score as a second feature (RAPID, D-A4).
   - (d) **Strongest option: a retrained reference** (a small Chronos-like model trained without the target datasets). The literature says this recovers ~92% of the attainable signal (Banaei 2026). It is expensive and conflicts with the current "no more fine-tuning / training" plan, so it is listed for completeness only.
4. **Aggregation.** Mean NLL over the horizon is dominated by noise tokens. Score only "structured" positions (low predictive entropy, or largest |context gain|) in the spirit of Min-K% and Lau 2026's position selection. Consider correlation-aware aggregation (Rossi 2025).
5. **Metrics.**
   - Add TPR at low FPR alongside AUC (LiRA 2022; Banaei 2026).
   - With few datasets per class, bootstrap CIs over datasets, not windows.
   - Report the CoDeC score (fraction) and the AUC separately by model size, to connect to the opposite size trends in the text literature.
6. **Framing sentence for the thesis (A1).** "Weak loss-based membership signal on Chronos is expected from (i) per-series predictability heterogeneity (Watson, Mattern, TSFMAudit) and (ii) a recipe that limits memorization (augmentation, under-training: Chronos paper; few effective epochs: Duan, Hayes). It is not evidence that no memorization occurred: a membership effect can be present at chance-level loss AUC (Banaei 2026; Johansson 2025)."

---

## 6. Reference list (deduplicated; all opened unless marked)

1. Aksu, T., Woo, G., Liu, J., Liu, X., Liu, C., et al. 2024. *GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation.* arXiv:2410.10393. Venue not verified. https://arxiv.org/abs/2410.10393
2. Ansari, A.F., Stella, L., Turkmen, C., Zhang, X., Mercado, P., et al. 2024. *Chronos: Learning the Language of Time Series.* TMLR 2024. arXiv:2403.07815.
3. Banaei, A., Shahzad, M.S., Maguire Jr., G.Q., Chiesa, M., Kostić, D. 2026. *From Training Exposure to Membership Evidence: A Controlled Study of OLMo 2.* arXiv:2610.41732.
4. Carlini, N., Tramèr, F., Wallace, E., Jagielski, M., Herbert-Voss, A., et al. 2021. *Extracting Training Data from Large Language Models.* USENIX Security 2021. arXiv:2012.07805.
5. Carlini, N., Chien, S., Nasr, M., Song, S., Terzis, A., Tramèr, F. 2022. *Membership Inference Attacks From First Principles (LiRA).* IEEE S&P 2022. arXiv:2112.03570.
6. Das, D., Zhang, J., Tramèr, F. 2024. *Blind Baselines Beat Membership Inference Attacks for Foundation Models.* DATA-FM @ ICLR 2025 / IEEE DLSP 2025. arXiv:2406.16201.
7. Duan, M., Suri, A., Mireshghallah, N., Min, S., Shi, W., et al. 2024. *Do Membership Inference Attacks Work on Large Language Models?* COLM 2024. arXiv:2402.07841.
8. Even, M., Berenfeld, C., Bleistein, L., Cebere, T., Josse, J., et al. 2026. *Causal Evaluation of Membership Inference Attacks.* arXiv:2602.02819. Abstract and introduction read.
9. Feng, K., Lan, S., Fang, Y., He, W., Ma, L., Lu, X., Ren, K. 2025. *Kairos: Toward Adaptive and Parameter-Efficient Time Series Foundation Models.* arXiv:2509.25826.
10. Goerg, G.M. 2013. *Forecastable Component Analysis (ForeCA).* ICML 2013. arXiv:1205.4591.
11. Hayes, J., Shumailov, I., Choquette-Choo, C.A., Jagielski, M., Kaissis, G., et al. 2025. *Exploring the limits of strong membership inference attacks on large language models.* NeurIPS 2025. arXiv:2505.18773.
12. He, Y., Li, B., Wang, Y., Yang, M., Wang, J., et al. 2024. *Is Difficulty Calibration All We Need? Towards More Practical Membership Inference Attacks (RAPID).* ACM CCS 2024. arXiv:2409.00426.
13. Hyndman, R.J., Athanasopoulos, G. 2021. *Forecasting: Principles and Practice*, 3rd ed. OTexts. Ch. 4 "Other features". https://otexts.com/fpp3/other-features.html
14. Johansson, N., Olsson, T., Nilsson, D., Östman, J., Hoseini, F. 2025. *Privacy Risks in Time Series Forecasting: User- and Record-Level Membership Inference.* arXiv:2509.04169 (v2, Feb 2026). Full PDF text read.
15. Koren, N., Goldsteen, A., Amit, G., Farkash, A. 2024. *Membership Inference Attacks Against Time-Series Models.* ACML 2024, PMLR 260. arXiv:2407.02870.
16. Lau, D.B., Pawlicki, F., Dubiński, J., Cygert, S. 2026. *Uncovering the Tells: Efficient Black-Box Audits for LLM Data Contamination.* arXiv:2611.30639.
17. Li, H., Xie, S., Shen, L., Li, Z., Chen, M., et al. 2026. *TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models.* arXiv:2605.26161. Local PDF.
18. Long, Y., Bindschaedler, V., Wang, L., Bu, D., Wang, X., et al. 2018. *Understanding Membership Inferences on Well-Generalized Learning Models.* arXiv:1802.04889. Venue not verified.
19. Maini, P., Jia, H., Papernot, N., Dziedzic, A. 2024. *LLM Dataset Inference: Did you train on my dataset?* NeurIPS 2024. arXiv:2406.06443.
20. Mattern, J., Mireshghallah, F., Jin, Z., Schölkopf, B., Sachan, M., Berg-Kirkpatrick, T. 2023. *Membership Inference Attacks against Language Models via Neighbourhood Comparison.* Findings of ACL 2023. arXiv:2305.18462.
21. Meeus, M., Shilov, I., Jain, S., Faysse, M., Rei, M., de Montjoye, Y.-A. 2025. *SoK: Membership Inference Attacks on LLMs are Rushing Nowhere (and How to Fix It).* IEEE SaTML 2025. arXiv:2406.17975.
22. Meyer, M., Kaltenpoth, S., Zalipski, K., Müller, O. 2025. *Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges.* arXiv:2510.13654.
23. Pennekamp, F., et al. 2019. *The intrinsic predictability of ecological time series and its potential to guide forecasting.* Ecological Monographs 89(2):e01359. Abstract read via bioRxiv 10.1101/350017; full text not read.
24. Rahimikia, E., Ni, H., Wang, W. 2025. *Re(Visiting) Time Series Foundation Models in Finance.* arXiv:2511.18578.
25. Rossi, L., Aerni, M., Zhang, J., Tramèr, F. 2025. *Membership Inference Attacks on Sequence Models.* DLSP 2025 (best paper). arXiv:2506.05126.
26. Shokri, R., Stronati, M., Song, C., Shmatikov, V. 2017. *Membership Inference Attacks against Machine Learning Models.* IEEE S&P 2017. arXiv:1610.05820.
27. Taleb, F., Gazeau, I., Laurent, M. 2025. *A new membership inference attack that spots memorization in generative and predictive models: Loss-Based with Reference Model algorithm (LBRM).* arXiv:2505.03490. Follow-up: arXiv:2603.24213 (2026).
28. Tobaben, M., Ito, H., Jälkö, J., He, Y., Honkela, A. 2025. *Impact of Dataset Properties on Membership Inference Vulnerability of Deep Transfer Learning.* NeurIPS 2025. arXiv:2402.06674.
29. Watson, L., Guo, C., Cormode, G., Sablayrolles, A. 2022. *On the Importance of Difficulty Calibration in Membership Inference Attacks.* ICLR 2022. arXiv:2111.08440.
30. Xie, R., Wang, J., Huang, R., Zhang, M., Ge, R., et al. 2024. *ReCaLL: Membership Inference via Relative Conditional Log-Likelihoods.* EMNLP 2024. arXiv:2406.15968. Local PDF; only the MIMIR / IID results were checked.
31. Yang, Y., Pradhan, G., Chen, Q., Kaski, S., Honkela, A. 2026. *Shift-aware score transport for privacy auditing without retraining.* arXiv:2610.31549. Abstract read.
32. Ye, J., Maddi, A., Murakonda, S.K., Bindschaedler, V., Shokri, R. 2022. *Enhanced Membership Inference Attacks against Machine Learning Models.* ACM CCS 2022. arXiv:2111.09679.
33. Yeom, S., Giacomelli, I., Fredrikson, M., Jha, S. 2018. *Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.* IEEE CSF 2018. arXiv:1709.01604.
34. Zarifzadeh, S., Liu, P., Shokri, R. 2024. *Low-Cost High-Power Membership Inference Attacks (RMIA).* ICML 2024. arXiv:2312.03262.
35. Zarzecki, W., Dubiński, J., Cygert, S. 2026. *The Reliability Gap in Benchmark Auditing: Distribution Shift and Scale as Failure Modes of Contamination Detection.* ECML PKDD 2026. arXiv:2606.03305. Local PDF.
36. Zawalski, M., Boubdir, M., Bałazy, K., Nushi, B., Ribalta, P. 2025. *Detecting Data Contamination in LLMs via In-Context Learning (CoDeC).* arXiv:2510.27055. Local PDF.
37. Zhang, J., Sun, J., Yeats, E., Ouyang, Y., Kuo, M., et al. 2025. *Min-K%++: Improved Baseline for Detecting Pre-Training Data from Large Language Models.* ICLR 2025. arXiv:2404.02936.
38. Zhang, Z., Stadie, B.C. 2026. *Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted Scores.* TMLR 2026. arXiv:2608.02985. Local PDF.

**Cited only through Semantic Scholar citation contexts (full text not opened):**
- Kaya, Y., et al. 2020. *On the Effectiveness of Regularization Against Membership Inference Attacks.* arXiv:2006.05336.
- Hisamoto, S., Post, M., Duh, K. 2019. *MIAs on Sequence-to-Sequence Models.* arXiv:1904.05506.
- Further context-only papers are named inline in the sections above.

**Mentioned but UNVERIFIED (not opened):**
- Feldman & Zhang 2020 (long-tail memorization). Only cited via LiRA and TSFMAudit.
- Kang, Hyndman & Smith-Miles 2017, IJF (TS instance spaces). Only the title page was seen, and it does not mention spectral entropy.
