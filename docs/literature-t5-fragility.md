# Literature review: CoDeC on Chronos-T5 and the "fragility" finding

Written 2026-10-23. Scope: help position our Chronos-T5 results (context lowers confidence almost everywhere; noise context separates seen/unseen almost as well as real context; harm grows linearly with context length) and design experiments E1-E5 soundly.

How I checked sources: for every paper below I opened the arXiv abstract page (or the HTML/PDF, or the proceedings page) and confirmed title, authors and year. Statements marked **[unverified]** are things I could not confirm from the source itself (for example, a number only seen in a search snippet). Statements marked **[my inference]** are my own reading of how a paper applies to us, not a claim the paper makes.

---

## 1. Summary: the takeaways that matter most

1. **Our "fragility" result has a direct precedent in LLM membership inference: ReCaLL.** Xie et al. (2024) found that putting *non-member* text in front of a target lowers the log-likelihood of *member* (training) targets more than of non-member targets, and that this works almost as well with *random or synthetic* prefixes. That is exactly our observation that Gaussian noise in front separates seen from unseen. So our result is not a strange Chronos artefact; it is a known effect. The honest framing is: on Chronos-T5, CoDeC behaves like a ReCaLL-type "prefix perturbation" attack, not like the "same-dataset context helps unseen data" story CoDeC tells for LLMs.

2. **The perturbation literature agrees on the direction, once you separate two kinds of "robustness".** If you measure *loss/likelihood change* under a perturbation, training samples change *more* (they sit in sharper minima / local maxima of likelihood): MERLIN, Neighbourhood attack, Noisy Neighbors, DetectGPT's curvature, Min-K%++, and CoDeC's own loss-landscape explanation. If you measure whether the *decision/output* stays the same, training samples are *more* robust (label-only attacks, paragraph-memorization localization). Our fragility is the first kind, so it fits the "sharp minimum" picture.

3. **The biggest threat to our AUC is distribution shift between the seen and unseen sets, not the method.** Several papers showed that most published LLM membership-inference "successes" came from members and non-members being drawn from different distributions; a "blind" classifier that never looks at the model can beat the attacks (Das, Zhang, Tramèr 2024; Duan et al. 2024; Meeus et al. 2024; Maini et al. 2024). Our seen/unseen split is defined by Chronos's authors' dataset choices, so "seen datasets are more regular/seasonal" is exactly this failure mode. E1 must include a blind baseline.

4. **"Foreign context hurts, and hurts more with length" is expected for Chronos-T5.** Length alone hurts LLMs even when the extra tokens are whitespace or masked (Du et al. 2025); softmax attention flattens as length grows (Nakanishi 2025); Flan-T5 is less robust to length/position shifts than decoder-only models (Liu et al. 2024). Chronos-T5 was trained only on single-series windows (TSMixup of at most 3 series, plus KernelSynth), never on "other series, then my series". Google needed *continued pretraining with separator tokens* to make TimesFM use other series in context (Das et al. 2024), and Amazon built a dedicated group-attention mechanism for Chronos-2. So context being out-of-distribution for Chronos-T5 is the default expectation.

5. **Chronos parrots, and the parroting lives in a few identifiable heads.** Zhang & Gilpin (2025/ICLR 2026) show TSFMs often forecast by copying motifs from their context; Bao et al. (2026) find that in Chronos's *cross-attention*, a few low-entropy "sharp" heads do the parroting and removing one can break it. This explains our +1.85 nats copy gain and why per-series scaling of context makes things worse (scaled context looks like copyable history). It also gives us concrete tools for E5 (attention entropy, stable rank of W_Q W_K^T, head ablation).

6. **Controlled, randomized contamination is the accepted gold standard.** The MIA SoK (Meeus et al.) recommends randomized fine-tuning designs; CoDeC itself validates by fine-tuning (scores rise to >90%). TSFMAudit (2026), the only TSFM contamination-audit paper I found, uses documented training sources as labels, names *dataset difficulty* as the main confound, and handles it with reference models; it does not do controlled injection. E4 would fill that gap for time series.

7. **With 17 vs 14 datasets, our AUCs are much less precise than they look.** Hanley-McNeil 95% intervals (my computation): AUC 0.86 -> about [0.73, 0.99]; 0.88 -> [0.76, 1.00]; noise 0.70 -> [0.52, 0.88]; 0.79 -> [0.63, 0.95]; plain loss 0.53 -> [0.32, 0.74]. The real-vs-noise difference is not established without a *paired* test on the same datasets (DeLong, or a dataset-level bootstrap / permutation test).

8. **Chronos's training protocol gives us a natural within-series experiment (E3).** The paper states that for in-domain (Benchmark I) datasets, the last H observations of each series were held out. Caveat: the model saw those datasets only through TSMixup (an original series appears unmixed with probability 1/3, after scaling) and random windows, so "seen" means "seen as scaled crops and mixtures".

---

## 2. Perturbation/robustness-based membership inference and contamination detection

**ReCaLL: Membership Inference via Relative Conditional Log-Likelihoods.** Roy Xie, Junlin Wang, Ruomin Huang, Minxing Zhang, Rong Ge, Jian Pei, Neil Zhenqiang Gong, Bhuwan Dhingra. EMNLP 2024. https://arxiv.org/abs/2406.15968
Score = LL(x | non-member prefix) / LL(x). Members lose more likelihood when a non-member prefix is added. Random prefixes perform about as well as real non-member prefixes (about 2.5% spread across prefix groups), and GPT-4o-generated synthetic prefixes give 85.4 vs 88.2 AUC with real ones; even one shot works and more shots help. Their stated hypothesis: the prefix introduces a distribution shift that affects memorized data more. On MIMIR (members and non-members from the *same* source) gains are much smaller, which they attribute to members and non-members being very similar.
*Bearing:* this is the closest precedent to our noise result, including the "more prefix = more signal" trend (our harm is linear in length). It also warns that much of the WikiMIA success may come from distribution shift; the same could be true for our seen/unseen split.

**Con-ReCall: Detecting Pre-training Data in LLMs via Contrastive Decoding.** Cheng Wang, Yiwei Wang, Bryan Hooi, Yujun Cai, Nanyun Peng, Kai-Wei Chang. COLING 2025. https://arxiv.org/abs/2409.03363
Score = (LL(x | non-member prefix) - gamma * LL(x | member prefix)) / LL(x): it contrasts a member-context prefix with a non-member-context prefix. (Authors as listed on arXiv; I confirmed title, venue and formula.)
*Bearing:* our "real context minus noise context" residual is exactly a Con-ReCall-style contrast. Reporting AUC of Delta_real - Delta_noise per sample is a principled, citable way to ask "is there anything dataset-specific beyond fragility?".

**Membership Inference Attacks against Language Models via Neighbourhood Comparison.** Justus Mattern, Fatemehsadat Mireshghallah, Zhijing Jin, Bernhard Schölkopf, Mrinmaya Sachan, Taylor Berg-Kirkpatrick. Findings of ACL 2023. https://arxiv.org/abs/2305.18462
Compares a sample's loss with the loss of synthetic "neighbours" (small word swaps); members have a lower loss than their neighbours by a larger margin. Competitive with reference-model attacks without needing data from the training distribution.
*Bearing:* perturbing the *target itself* (small jitter, small time warps, adding small noise to the target's own history) is a natural extra baseline for us: if fragility is "sharp minimum", target-perturbation should also separate seen/unseen.

**Noisy Neighbors: Efficient membership inference attacks against LLMs.** Filippo Galli, Luca Melis, Tommaso Cucinotta. 2024. https://arxiv.org/abs/2406.16565
Adds Gaussian noise in the *embedding* space of the target and compares perplexity; "the target model will show a larger difference in perplexity between a training sample and its neighbors than between a test sample and its neighbors".
*Bearing:* same direction as our fragility. For Chronos we can add noise to the token embeddings of the target's own 128-step history (no foreign context at all) as a cheap control that isolates "sharpness" from "attention dilution".

**Revisiting Membership Inference Under Realistic Assumptions (MERLIN).** Bargav Jayaraman, Lingxiao Wang, Katherine Knipmeyer, Quanquan Gu, David Evans. PETS 2021. https://arxiv.org/abs/2005.10881
MERLIN uses the idea that training members sit near a local minimum of the loss: adding random noise to the input increases the loss more often for members.
*Bearing:* classic, model-agnostic statement of the "sharp minimum" mechanism behind our fragility.

**DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.** Eric Mitchell, Yoonho Lee, Alexander Khazatsky, Christopher D. Manning, Chelsea Finn. ICML 2023. https://arxiv.org/abs/2301.11305
Text the model generated sits in regions of negative curvature of log-probability: perturbations lower its likelihood more. Not a membership paper, but the same mathematical idea (a sample at a local maximum loses likelihood under any perturbation).

**Min-K%++: Improved Baseline for Detecting Pre-Training Data from Large Language Models.** Jingyang Zhang, Jingwei Sun, Eric Yeats, Yang Ouyang, Martin Kuo, Jianyi Zhang, Hao Frank Yang, Hai Li. ICLR 2025 (spotlight). https://arxiv.org/abs/2404.02936
Frames training samples as local maxima (modes) of the model's conditional distribution at each position, and scores how far the observed token is above the mean of the predictive distribution.
*Bearing:* a cheap per-step, no-context baseline for us (Chronos outputs a categorical distribution over 4096 bins, so Min-K%++ transfers directly). Also **Detecting Pretraining Data from Large Language Models (Min-K% Prob)**, Weijia Shi, Anirudh Ajith, Mengzhou Xia, Yangsibo Huang, Daogao Liu, Terra Blevins, Danqi Chen, Luke Zettlemoyer, ICLR 2024, https://arxiv.org/abs/2310.16789, is the predecessor. TSFMAudit found static, loss-type baselines nearly useless on TSFMs, which matches our plain-loss AUC of 0.53.

**Practical Membership Inference Attacks against Fine-tuned Large Language Models via Self-prompt Calibration (SPV-MIA).** Wenjie Fu, Huandong Wang, Chen Gao, Guanghua Liu, Yong Li, Tao Jiang. NeurIPS 2024. https://arxiv.org/abs/2311.06062
Uses "probabilistic variation" (how likelihood changes under paraphrase-like perturbations) as the membership signal and calibrates with a reference set generated by the model itself.
*Bearing:* another instance of "members are local maxima"; the self-generated reference idea could be used to produce matched synthetic contexts (sample from Chronos itself as context).

**Memorization Through the Lens of Curvature of Loss Function Around Samples.** Isha Garg, Deepak Ravikumar, Kaushik Roy. 2023 (ICML 2024). https://arxiv.org/abs/2307.05831
High loss curvature around a training sample marks memorized (mislabeled, long-tail, duplicated) samples.
*Bearing:* supports the sharp-minimum explanation. Caution [my inference]: in their setting, the *atypical* samples are the sharp ones. In ours, seen datasets may be the *regular* ones. That is a hint that dataset regularity and membership could both affect sharpness, and must be separated (E1).

**Label-Only Membership Inference Attacks.** Christopher A. Choquette-Choo, Florian Tramèr, Nicholas Carlini, Nicolas Papernot. ICML 2021. https://arxiv.org/abs/2007.14321
Members' *predicted labels* are more robust to augmentations and adversarial perturbations.
*Bearing:* the "opposite" direction, but for a different quantity (the decision, not the loss). Both are consistent with members being deep in a sharp, low-loss basin: the argmax stays put, but the loss rises quickly. For Chronos, the analogue is: the *median forecast* of seen data may be stable under context while its *log-likelihood* drops. Worth checking both (CRPS/MASE of the point forecast vs log-likelihood).

**Localizing Paragraph Memorization in Language Models.** Niklas Stoehr, Mitchell Gordon, Chiyuan Zhang, Owen Lewis. 2024. https://arxiv.org/abs/2403.19851
Memorized continuations are "harder to corrupt than non-memorized ones" by perturbing prefix tokens; a few distinctive early tokens matter most.
*Bearing:* again decision-level robustness of *strongly* (verbatim) memorized text. Chronos's exposure to a dataset is weak (random windows, mixtures), so we are in the "weak memorization / sharp loss" regime, not the verbatim regime [my inference].

**On the Importance of Difficulty Calibration in Membership Inference Attacks.** Lauren Watson, Chuan Guo, Graham Cormode, Alexandre Sablayrolles. ICLR 2022. https://arxiv.org/abs/2111.08440
Raw MIA scores mostly track how *easy* a sample is; subtracting a per-sample difficulty estimate (e.g., from a reference model) sharply reduces false positives.
*Bearing:* "seen datasets are more regular" is a difficulty confound. Our noise/shuffled controls are a form of calibration; E1 should add explicit difficulty features.

**CoDeC itself (for reference).** Michał Zawalski, Meriem Boubdir, Klaudia Bałazy, Besmira Nushi, Pablo Ribalta. 2025. https://arxiv.org/abs/2510.27055
Relevant details from our local PDF: Section 2.5 lists four intuitions, including "context disrupts memorization" and "overfitted models sit in narrow local minima that are more easily destabilized". Appendix says that for very diverse datasets "in-context examples act like random noise, potentially yielding CoDeC scores up to 60%, even for unseen data", and recommends comparing scores *across models on the same dataset*. Section 3.3: fine-tuning on a dataset drives CoDeC to >90%; Fig. 8: confidence under fine-tuning and under more context follow the same pattern.
*Bearing:* CoDeC's own authors anticipate that context can act as noise. Our finding is that, for Chronos-T5, it acts as noise for *every* dataset.

---

## 3. Distribution shift as the confound in membership/contamination evaluation

**Blind Baselines Beat Membership Inference Attacks for Foundation Models.** Debeshee Das, Jie Zhang, Florian Tramèr. 2024 (DATA-FM @ ICLR 2025). https://arxiv.org/abs/2406.16201
On 8 published MIA evaluation sets, attacks that never look at the model (they only tell the member and non-member distributions apart) beat state-of-the-art attacks.
*Bearing:* the single most important control for us: can a classifier on *dataset features only* (seasonality strength, spectral entropy, frequency, length) separate our 17 seen from 14 unseen datasets with AUC near 0.86? If yes, our AUC says little about membership.

**Do Membership Inference Attacks Work on Large Language Models?** Michael Duan, Anshuman Suri, Niloofar Mireshghallah, Sewon Min, Weijia Shi, Luke Zettlemoyer, Yulia Tsvetkov, Yejin Choi, David Evans, Hannaneh Hajishirzi. COLM 2024. https://arxiv.org/abs/2402.07841
On IID member/non-member splits of the Pile, MIAs are barely above chance; apparent successes came from temporal distribution shift (same domain, different time).
*Bearing:* E3 (within-series time split) has exactly this risk: the held-out last H values are *later in time* than the trained part, so any drift (level shifts, COVID) changes the score. A pseudo-split control is needed (see E3).

**SoK: Membership Inference Attacks on LLMs are Rushing Nowhere (and How to Fix It).** Matthieu Meeus, Igor Shilov, Shubham Jain, Manuel Faysse, Marek Rei, Yves-Alexandre de Montjoye. SaTML 2025. https://arxiv.org/abs/2406.17975
All post-hoc member/non-member datasets they examined have strong distribution shifts. Recommended fixes: randomized splits, injected randomized sequences, randomized fine-tuning, and post-hoc control of distribution differences.
*Bearing:* directly motivates E4 (random assignment of datasets to "fine-tuned" vs "not") as the confound-free test.

**LLM Dataset Inference: Did you train on my dataset?** Pratyush Maini, Hengrui Jia, Nicolas Papernot, Adam Dziedzic. NeurIPS 2024. https://arxiv.org/abs/2406.06443
Shows MIA successes are confounded by non-members from a different distribution; proposes *dataset-level* inference that combines several MIA features and runs a statistical test (t-test) between a suspect set and a known-unseen set *from the same distribution*; p < 0.1 with no false positives across Pile subsets.
*Bearing:* this is the closest "dataset-level" analogue to CoDeC. Their key requirement, a validation set from the same distribution known to be unseen, is exactly what E3 (held-out last H) and E4 (held-out series within an assigned dataset) can provide.

---

## 4. Irrelevant/distracting context and length effects

**Large Language Models Can Be Easily Distracted by Irrelevant Context.** Freda Shi, Xinyun Chen, Kanishka Misra, Nathan Scales, David Dohan, Ed Chi, Nathanael Schärli, Denny Zhou. ICML 2023. https://arxiv.org/abs/2302.00093
Adding irrelevant sentences to math problems (GSM-IC) sharply lowers accuracy.
*Bearing:* baseline fact that irrelevant context hurts even capable models; for us the "irrelevant context" is other series.

**Making Retrieval-Augmented Language Models Robust to Irrelevant Context.** Ori Yoran, Tomer Wolfson, Ori Ram, Jonathan Berant. ICLR 2024. https://arxiv.org/abs/2310.01558
Irrelevant retrieved passages hurt; robustness needs filtering or training with mixed relevant/irrelevant contexts.
*Bearing:* robustness to foreign context is *learned*; Chronos-T5 never had the chance (see Das et al. 2024 and Chronos-2 below).

**Same Task, More Tokens: the Impact of Input Length on the Reasoning Performance of Large Language Models.** Mosh Levy, Alon Jacoby, Yoav Goldberg. ACL 2024. https://arxiv.org/abs/2402.14848
Accuracy drops with padding length, far below the context limit, for every padding type, with different intensity.

**Context Length Alone Hurts LLM Performance Despite Perfect Retrieval.** Yufeng Du, Minyang Tian, and co-authors. 2025. https://arxiv.org/abs/2510.05381
Performance drops 13.9-85% with longer input even when distractor tokens are whitespace, and even when they are *masked* so the model can only attend to relevant tokens.
*Bearing:* our "harm grows linearly with length, separators don't help" pattern matches. The masked result is a useful hint for E5: harm can come from changed positions alone, not only from attention to junk. For T5 (relative position buckets), pure position shifts matter less [my inference], so a "masked context" condition is a cleaner test in our case than in theirs.

**Scalable-Softmax Is Superior for Attention.** Ken M. Nakanishi. 2025. https://arxiv.org/abs/2501.19399
As input length grows, the maximum softmax weight shrinks and attention flattens, reducing the ability to focus on key tokens.
*Bearing:* a mechanism for our "attention dilution" hypothesis that predicts a specific signature: the decoder's cross-attention mass on the own-history positions should fall as context grows, roughly in proportion to the harm. E5 can test this directly.

**Lost in the Middle: How Language Models Use Long Contexts.** Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, Percy Liang. TACL 2024. https://arxiv.org/abs/2307.03172
Relevant information is used best at the start or end of the input. The paper also evaluates encoder-decoder models (Flan-T5-XXL, Flan-UL2) and reports they are "less robust to shifts in position and length relative to their training-time maximum sequence length".
*Bearing:* our own history sits at the end of the encoder input (good position), but total length (384+128 = 512) equals Chronos's training context, so we are at, not beyond, the trained length.

**Efficient Streaming Language Models with Attention Sinks.** Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. ICLR 2024. https://arxiv.org/abs/2309.17453
Models dump large attention mass on a few early tokens ("sinks") regardless of content.
*Bearing:* in E5, check whether Chronos's cross-attention has sinks (the first encoder position or the EOS token). If the sink moves when we prepend context, that alone can change predictions, and might explain why our EOS separator *hurt*.

---

## 5. Mechanistic analysis of in-context learning and copying (methods we can use on T5)

### 5.1 Directly about time-series foundation models / Chronos

**Context parroting: A simple but tough-to-beat baseline for foundation models in scientific machine learning.** Yuanzhao Zhang, William Gilpin. ICLR 2026. https://arxiv.org/abs/2505.11349
A model that copies the continuation of the best-matching motif in the context beats leading TSFMs (including Chronos) on chaotic systems; when not parroting, models fall back to the mean. They tie parroting to induction heads.
*Bearing:* explains our +1.85 nats when the answer is in front, and predicts that foreign context *with similar motifs* is dangerous (the model copies the wrong continuation), which fits "per-series scaling makes it worse". A "parroting baseline" (nearest-motif copy from the context) is a cheap reference to compare Chronos's with-context forecast against.

**Universal Redundancies in Time Series Foundation Models.** Anthony Bao, Venkata Hasith Vattikuti, Jeffrey Lai, William Gilpin. 2026. https://arxiv.org/abs/2602.01605
Studies Chronos, Chronos-Bolt, Chronos-2, TimesFM 2.5, Toto, Moirai 1.1 with layer/head ablations, direct logit attribution, and the stable rank of each head's W_Q W_K^T. Low-entropy "sharp" heads cause parroting and seasonality bias; for Chronos's cross-attention, "removing a single sharp head can break the parroting". Entire middle layers can be ablated with little effect.
*Bearing:* the most directly usable method paper for E5. It tells us where to look (sharp cross-attention heads) and gives a weight-only way to find them (stable rank).

**Dissecting Chronos: Sparse Autoencoders Reveal Causal Feature Hierarchies in Time Series Foundation Models.** Anurag Mishra. ICLR 2026 TSALM workshop. https://arxiv.org/abs/2603.10071
SAEs on Chronos-T5-Large: early encoder layers encode frequency features, the mid-encoder holds the most causally important change-detection features, and ablating the final encoder's features can even improve CRPS.
*Bearing:* suggests the mid-encoder as the layer where a foreign-context "change point" (the boundary between context and own history) may be detected. That could be how the seam between context and target is represented, and possibly why seams hurt.

**Exploring Representations and Interventions in Time Series Foundation Models.** Michał Wiliński, Mononito Goswami, Willa Potosnak, Nina Żukowska, Artur Dubrawski. ICML 2025. https://arxiv.org/abs/2409.12915
Linear CKA across layers of MOMENT, Chronos (tiny 8M to large 710M) and Moirai shows block-like redundancy; linear probes find concepts like periodicity and trend; steering vectors can add periodicity/trend.
*Bearing:* a ready-made recipe (CKA, Fisher discriminant probes) for the "representation shift" analysis in E5, already shown to work on Chronos-T5. A "periodicity direction" could also be used in E1 to quantify regularity *as the model sees it*.

### 5.2 General methods

**In-context Learning and Induction Heads.** Catherine Olsson, Nelson Elhage, Neel Nanda, and 23 co-authors (Anthropic). 2022. https://arxiv.org/abs/2209.11895
Induction heads implement [A][B] ... [A] -> [B] and emerge when in-context learning appears. Their standard diagnostics are a *prefix-matching score* (attention from a token to the token after an earlier copy of itself, measured on repeated random sequences) and a *copying score* (whether the head's output raises the logit of the attended token). (The definitions are in the paper body; the abstract page does not define them.)
*Bearing:* for Chronos, run the same test with a repeated random token sequence: encoder input = random tokens R, decoder target = R again. Score each cross-attention head by attention mass on encoder position j+1 when the decoder's previous token matches encoder token j.

**Analyzing the Source and Target Contributions to Predictions in Neural Machine Translation.** Elena Voita, Rico Sennrich, Ivan Titov. ACL 2021. https://arxiv.org/abs/2010.10907
Uses layer-wise relevance propagation (whose contributions sum to a fixed total) to split each prediction of an encoder-decoder Transformer into "source" (encoder) vs "target prefix" (decoder) contributions; more training data means more reliance on the source.
*Bearing:* the encoder-decoder analogue of what we need. We want a finer split *within* the source: context positions vs own-history positions vs the decoder prefix (teacher-forced future). It also gives a principled way to ask whether, under context, the model shifts weight onto its own decoder prefix.

**Attention is Not Only a Weight: Analyzing Transformers with Vector Norms.** Goro Kobayashi, Tatsuki Kuribayashi, Sho Yokoi, Kentaro Inui. EMNLP 2020. https://arxiv.org/abs/2004.10102
Uses ||alpha_ij * f(x_j)|| (attention weight times the norm of the transformed value) instead of alpha_ij alone; raw weights overstate attention to special tokens.
*Bearing:* use norm-weighted attention mass, not raw attention, when comparing context vs own-history in E5, especially around EOS/first-position sinks.

**Quantifying Attention Flow in Transformers.** Samira Abnar, Willem Zuidema. ACL 2020. https://arxiv.org/abs/2005.00928
"Attention rollout/flow" propagates attention through layers and tracks token importance better than single-layer weights.
*Bearing:* use for the encoder side: how much of the own-history positions' final encoder representation comes from context positions (encoder self-attention mixes them before the decoder ever sees them).

**Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.** Fred Zhang, Neel Nanda. ICLR 2024. https://arxiv.org/abs/2309.16042
Guidance for causal patching: which corruption to use, logit-difference vs probability metrics, and how these choices change conclusions.
*Bearing:* E5 causal step: patch the own-history encoder states from the no-context run into the with-context run (and the reverse). This separates "context corrupts the target's encoder representation" from "context steals decoder cross-attention".

(Also standard and useful: CKA, Kornblith et al. 2019, https://arxiv.org/abs/1905.00414, and the caution in "Attention is not Explanation", Jain & Wallace 2019, https://arxiv.org/abs/1902.10186: attention weights are descriptive, so pair them with interventions. I recognize both and did not re-open them.)

### 5.3 Why foreign context is out-of-distribution for Chronos-T5

**In-Context Fine-Tuning for Time-Series Foundation Models.** Abhimanyu Das, Matthew Faw, Rajat Sen, Yichen Zhou. ICML 2025. https://arxiv.org/abs/2410.24087
To make TimesFM use other related series in context, they *continued pretraining* with a learnable separator token after each example. They explain why: naively concatenating examples (e.g., several linear trends) "may appear to the model as an entirely different time-series (e.g., a triangle wave)". They do not report base TimesFM with in-context examples.
*Bearing:* strongest citation for "a single-series TSFM reads concatenated foreign series as one strange series". Our separator experiments (masked gap, EOS) are the zero-training version of their fix; their result implies the separator only helps once the model is *trained* to use it.

**Chronos-2: From Univariate to Universal Forecasting.** Abdul Fatir Ansari et al. (Amazon). 2025. https://arxiv.org/abs/2510.15821
Adds "group attention" across series in a group, with no positional order across series, trained on synthetic multivariate structure, specifically to enable in-context learning across series.
*Bearing:* we do not study Chronos-2, but it documents Amazon's own view that Chronos-T5 lacked cross-series in-context learning.

---

## 6. Memorization, contamination and membership inference in time series

**TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models.** Hongkai Li, Shifeng Xie, Lefei Shen, Zhuo Li, Mouxiang Chen, Xiaobin Zhang, Han Fu, Jianling Sun, Xiaoxue Ren, Chenghao Liu. 2026. https://arxiv.org/abs/2605.26161
Audits 6 TSFMs (Chronos, TiRex, TimesFM 2.0, Kairos, Moirai 1, Moirai 2) on 187 datasets, with labels from documented training sources (label 1 only if official sources say the dataset was used). Method: a short fine-tuning "probe"; contaminated datasets show faster loss reduction with smaller weight movement, compared against reference models with no exposure. They name *dataset difficulty* as the main bias. Ten baselines adapted from LLMs (raw loss, loss-drop rate, LiRA variants, frequency-domain Min-K) are near zero in MCC; their best reaches MCC about 0.125. No controlled injection. Model sizes are not stated in what I read.
*Bearing:* (a) independent evidence that plain loss fails on TSFMs (our 0.53); (b) CoDeC/ReCaLL-type context methods are *not* among their baselines, so our work is complementary; (c) their reference-model idea is the cleanest fix for difficulty confounds; (d) their very low absolute numbers suggest that our 0.86 AUC on 31 datasets deserves skepticism until E1/E4 are done. Its "fine-tune and watch the adaptation" idea is also exactly CoDeC's "ICL approximates fine-tuning" claim, so E4 can compare both scores on the same runs.

**Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges.** Marcel Meyer, Sascha Kaltenpoth, Kevin Zalipski, Oliver Müller. 2025. https://arxiv.org/abs/2510.13654
Two leakage types: sample overlap from reused datasets, and temporal overlap of correlated train/test series. A dataset-lineage study of 22 TSFMs found that only 6% of 401 datasets were never used in any model's pre-training or fine-tuning. A stock-index example with COVID-period overlap: MAE 248 vs 439. A search snippet also claimed "0.1% pretraining overlap reduces MAPE by 8-29 points"; **[unverified]**, I could not find that number in the HTML I fetched (it refers to a Moirai appendix experiment).
*Bearing:* "unseen" datasets may share *time periods* with seen ones (e.g., electricity or traffic from the same years). That is a softer form of contamination that CoDeC (and E1) should acknowledge. Our unseen group is probably not fully clean for Chronos either, if any unseen dataset shares series with TSMixup sources.

**Privacy Risks in Time Series Forecasting: User- and Record-Level Membership Inference.** Nicolas Johansson, Tobias Olsson, Daniel Nilsson, Johan Östman, Fazeleh Hoseini. 2025. https://arxiv.org/abs/2509.04169
LiRA/RMIA adapted to forecasting (LSTM, N-HiTS on EEG and electricity-load data), plus a multi-signal LiRA using trend/seasonality and a learned "Deep Time Series" attack. User-level attacks often reach perfect detection; vulnerability rises with longer horizons and smaller training populations.
*Bearing:* (a) "user-level" (all windows of one entity) is the analogue of our dataset-level question, and it is much easier than record-level; (b) membership signal grows with horizon. We could check whether our per-step signal grows over the 64 future steps; we found the harm is constant over steps, which hints at a global effect (dilution) rather than memorized continuations [my inference].

**Membership Inference Attacks Against Time-Series Models.** Noam Koren, Abigail Goldsteen, Guy Amit, Ariel Farkash. ACML 2024 (PMLR v260). https://proceedings.mlr.press/v260/koren25a.html
Adds seasonality (multivariate Fourier) and trend (polynomial fit) features to MIAs on medical time series; these improve attacks.
*Bearing:* seasonality/trend are membership-relevant features *and* our suspected confound. Good source for the concrete regularity features in E1.

**Uncovering Memorization in Timeseries Imputation models: LBRM Membership Inference and its link to attribute Leakage.** Faiz Taleb, Ivan Gazeau, Maryline Laurent. 2026. https://arxiv.org/abs/2603.24213
Reference-model MIA on imputation models (attention and autoencoder). Peripheral; shows reference-model calibration is standard in TS MIA too.

**Chronos: Learning the Language of Time Series.** Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama Sundar Rangapuram, Sebastian Pineda Arango, Shubham Kapoor, Jasper Zschiegner, Danielle C. Maddix, Hao Wang, Michael W. Mahoney, Kari Torkkola, Andrew Gordon Wilson, Michael Bohlke-Schneider, Yuyang Wang. TMLR 2024. https://arxiv.org/abs/2403.07815
Facts relevant to us (from the paper HTML and the official training config `scripts/training/configs/chronos-t5-small.yaml` on GitHub):
- Mean scaling (by the mean absolute value of the context), 4096 tokens, uniform bins in [-15, 15], EOS used in training (`use_eos_token: true`).
- Training: context 512, prediction 64, random windows sliced from series (`min_past: 60`), 200k steps, lr 1e-3 with linear decay, random init from T5-efficient configs, effective batch 256.
- Training data = **TSMixup 10M (probability 0.9) + KernelSynth 1M (0.1)**. TSMixup mixes k ~ U{1,...,3} scaled series with Dirichlet weights; "original time series are adequately represented since they are included in the TSMixup augmentations with probability 1/3". KernelSynth: GP samples from a kernel bank (linear, RBF, periodic, ...) combined with + and x. (The exact alpha, l_min/l_max, J were not in the text I fetched; **[unverified]**, check the appendix and the GitHub generation script.)
- 28 training datasets (13 pretraining-only + 15 Benchmark I in-domain), 27 Benchmark II zero-shot datasets. "For both in-domain (I) and zero-shot (II) benchmark datasets, we used the last H observations of each time series as a held-out test set".
- Sizes: tiny 8M, mini 20M, small 46M, base 200M, large 710M.
*Bearing:* (a) "seen" means seen as random scaled crops and as mixtures, never as "series A then series B". Membership is therefore distributional, not verbatim, which fits a "fragility/sharpness" signal better than a "memorized continuation" signal. (b) TSMixup *is* a training-time version of "foreign series added to my series", but as a weighted *sum* in the same time window, not a prefix, so it does not prepare the model for our prefix layout [my inference]. (c) KernelSynth means Chronos was trained heavily on very regular, periodic synthetic series. That could make the model sharp around *any* regular pattern, which is exactly the confound in E1. (d) The held-out last H enables E3.

**GIFT-Eval: A Benchmark For General Time Series Forecasting Model Evaluation.** Taha Aksu et al. (Salesforce). 2024. https://arxiv.org/abs/2410.10393
A benchmark with a separate pretraining corpus designed to be leakage-free. Title/ID confirmed; contents not re-checked.

---

## 7. Controlled contamination and dose-response

**Data Contamination: From Memorization to Exploitation.** Inbal Magar, Roy Schwartz. ACL 2022. https://arxiv.org/abs/2203.08242
Pretrains BERT on Wikipedia plus injected test sets; models can memorize contaminated data without exploiting it; both depend on model size and number of duplicates.
*Bearing:* in E4, measure both "exploitation" (does forecasting error on the contaminated group drop?) and "detectability" (does CoDeC/fragility rise?). They need not move together.

**Investigating Data Contamination for Pre-training Language Models.** Minhao Jiang, Ken Ziyu Liu, Ming Zhong, Rylan Schaeffer, Siru Ouyang, Jiawei Han, Sanmi Koyejo. 2024. https://arxiv.org/abs/2401.06059
Pretrains GPT-2 from scratch with evaluation data injected at varying repetition counts; separates text-only vs text-plus-answer contamination; critiques n-gram contamination definitions. (Specific dose-response shapes **[unverified]**; I only read the abstract.)
*Bearing:* template for a repetition-count dose axis in E4.

**How Much Can We Forget about Data Contamination?** Sebastian Bordt, Suraj Srinivas, Valentyn Boreiko, Ulrike von Luxburg. ICML 2025. https://arxiv.org/abs/2410.03249
Contamination effects grow with repetitions (up to 144) and model size, but are forgotten when training continues on enough other data.
*Bearing:* in E4, keep fine-tuning on a replay mix after exposure and score at several later checkpoints: does the CoDeC signal decay (forgetting) or persist? This also matters for interpreting Chronos itself (in-domain datasets are about 2/3 of the time seen only as mixtures).

**Quantifying Memorization Across Neural Language Models.** Nicholas Carlini, Daphne Ippolito, Matthew Jagielski, Katherine Lee, Florian Tramèr, Chiyuan Zhang. ICLR 2023. https://arxiv.org/abs/2202.07646
Memorization grows log-linearly with model size, duplication count, and prompt (context) length.
*Bearing:* gives a prediction for E2: if our signal is membership, it should grow with Chronos size. CoDeC reports slightly *lower* scores for larger LLMs, so the direction is not settled; E2 will tell.

**Memorization Without Overfitting: Analyzing the Training Dynamics of Large Language Models.** Kushal Tirumala, Aram H. Markosyan, Luke Zettlemoyer, Armen Aghajanyan. NeurIPS 2022. https://arxiv.org/abs/2205.10770
Larger models memorize faster, before they overfit.
*Bearing:* in E4, compare tiny vs small (if budget allows): the larger model should reach a given CoDeC score in fewer steps.

**Demystifying Verbatim Memorization in Large Language Models.** Jing Huang, Diyi Yang, Christopher Potts. EMNLP 2024. https://arxiv.org/abs/2407.17817
Injects sequences into Pythia checkpoints; verbatim memorization needs non-trivial repetition, and later (better) checkpoints memorize more.
*Bearing:* "injection into checkpoints" design for E4; repetition is needed for strong effects.

**Proving Test Set Contamination in Black Box Language Models.** Yonatan Oren, Nicole Meister, Niladri Chatterji, Faisal Ladhak, Tatsunori B. Hashimoto. ICLR 2024. https://arxiv.org/abs/2310.17623
Exchangeability test: if a benchmark was not seen, every ordering of its examples is equally likely, so a canonical ordering being more likely than shuffles is evidence of contamination; gives exact p-values.
*Bearing:* two uses. (a) The statistical idea (permutation under a null of exchangeability) is the right way to get p-values with few datasets. (b) A time-series analogue: for seen data, the *true temporal order* of a window may be much more likely than block-shuffled orders, more so than for unseen data [my inference; untested].

**Evading Data Contamination Detection for Language Models is (too) Easy.** Jasper Dekoninck, Mark Niklas Müller, Maximilian Baader, Marc Fischer, Martin Vechev. 2024. https://arxiv.org/abs/2402.02823
Shows detectors can be evaded by contaminating in specific ways (e.g., rephrased data).
*Bearing:* in E4, include an "augmented contamination" arm (fine-tune on rescaled/jittered/mixed versions of group A, like TSMixup) to check whether the detector still fires. CoDeC reports it survives crops and augmentations in text.

---

## 8. Statistics for dataset-level AUC with few datasets

Not all of these are ML papers; they are the standard references.

- **DeLong, DeLong & Clarke-Pearson (1988)**, "Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach", *Biometrics* 44(3):837-845. Standard error of an AUC and a *paired* test for two AUCs computed on the same items. Use it for "real context vs noise context" on the same 31 datasets. (Known reference; not re-fetched.)
- **Hanley & McNeil (1982)**, "The meaning and use of the area under a ROC curve", *Radiology* 143:29-36. Quick closed-form SE. My computation for n=17 seen, 14 unseen: AUC 0.53 +/- 0.10 (95% CI 0.32-0.74); 0.70 +/- 0.09 (0.52-0.88); 0.79 +/- 0.08 (0.63-0.95); 0.86 +/- 0.07 (0.73-0.99); 0.88 +/- 0.06 (0.76-1.00).
- **Janes & Pepe (2009)**, "Adjusting for covariate effects on classification accuracy using the covariate-adjusted receiver operating characteristic curve", *Biometrika* 96(2):371-382 (verified via RePEc). The covariate-adjusted ROC compares each "positive" only with "negatives" that have similar covariate values. This is exactly "AUC of seen vs unseen at matched regularity".
- **Agarwal, Schwarzer, Castro, Courville, Bellemare (2021)**, "Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS 2021, https://arxiv.org/abs/2108.13264. Practical guidance for few tasks/few runs: report interval estimates, use stratified bootstrap CIs, robust aggregates. Transfer: bootstrap over *datasets* (stratified by seen/unseen), and within each draw also resample series.
- **Demšar (2006)**, "Statistical Comparisons of Classifiers over Multiple Data Sets", *JMLR* 7:1-30. Wilcoxon signed-rank / Friedman tests across datasets; useful for E2 (comparing conditions/model sizes on the same datasets).
- **Maini et al. 2024** and **Oren et al. 2024** (above): dataset-level hypothesis tests (t-test vs a same-distribution held-out set; exchangeability permutation test).

Practical rules [my synthesis]:
1. The *dataset* is the unit of analysis. Never compute a p-value treating thousands of samples as independent when the question is about 31 datasets.
2. Use a two-level (hierarchical) bootstrap: resample datasets within each group, then series within datasets. This gives CIs that include both sources of noise.
3. For comparing conditions (real vs noise vs shuffled; small vs large), use *paired* tests on the same datasets and the same random context draws (common random numbers). Paired differences are far more precise than comparing two independent CIs.
4. For "is the AUC above 0.5?", use the exact permutation test of the seen/unseen labels (C(31,14), about 2.65e8 relabellings, so use about 1e5 random permutations). With random assignment (E4), this test is exact and confound-free.
5. Pre-register (write down before running) the primary metric and comparison for each experiment, because we now have many conditions and the multiple-comparisons risk is real.

---

## 9. Implications for our experiments

### E1: Is fragility just dataset regularity? (confound analysis)

Goal: separate "seen" from "regular/easy".

1. **Measure regularity per series, then aggregate per dataset.** Candidate features (pick 3-4 and fix them before looking at results):
   - STL seasonal strength and trend strength (the Hyndman "tsfeatures" definitions, Wang, Smith & Hyndman 2006, *Data Mining and Knowledge Discovery*; known reference, not re-fetched).
   - Spectral entropy / forecastability (Goerg, "Forecastable Component Analysis", ICML 2013, https://arxiv.org/abs/1205.4591).
   - Autocorrelation at lag 1 and at the seasonal lag; in-sample MASE of seasonal-naive (how much simple copying works).
   - Chronos's own no-context NLL and the no-context *Min-K%++* score (the model's view of difficulty).
   - Sampling frequency and series length (metadata).
2. **Blind baseline (Das et al. 2024).** AUC of each feature, and of a 2-feature logistic regression with leave-one-dataset-out cross-validation, for seen vs unseen. If the blind AUC is close to 0.86, report that plainly: the seen/unseen comparison cannot tell membership from regularity.
3. **Adjusted comparison.** (a) Regress per-dataset fragility (e.g., mean Delta_noise) on seen + one regularity covariate (31 points support at most 2-3 covariates). (b) Covariate-adjusted AUC (Janes & Pepe): compare each seen dataset only with unseen datasets in the same regularity tercile. (c) Within-dataset check: inside each dataset, correlate per-series fragility with per-series regularity. If regularity drives fragility *within* both seen and unseen datasets with the same slope, and the seen/unseen gap disappears at matched regularity, fragility is a regularity effect.
4. **Synthetic probes with known membership status.** Generate new series that Chronos cannot have seen, at controlled regularity: (i) fresh KernelSynth-style GP samples (seen *distribution*, unseen samples), (ii) pure sinusoids + noise at several SNRs, (iii) random walks / AR(1). Run the noise-context fragility test on them. If very regular synthetic series are as fragile as seen datasets, regularity alone explains a lot. KernelSynth is an especially useful middle case, because Chronos was trained on 1M of them.
5. **Decision-level vs loss-level.** Also report the change in point-forecast error (MASE/CRPS of the median) under noise context. The label-only MIA literature suggests members may keep their point forecast while losing likelihood; regular series may behave differently.

### E2: Model-size sweep (tiny, mini, small, base, large) with controls

1. Conditions per size: no context; same-dataset real; same-dataset shuffled (keep your current definition); Gaussian noise (matched mean/std); **other-dataset context** (a) from another seen dataset, (b) from another unseen dataset; constant context (all values = target mean); and the target's own earlier history (positive control). Optionally, **masked context** (context tokens present but cross-attention to them masked), following Du et al. 2025, to separate position/length effects from content.
2. Use the same target windows and the same context draws for all sizes (common random numbers), so differences between sizes are paired.
3. Primary metrics per size: AUC(seen vs unseen) of (i) Delta_real, (ii) Delta_noise, (iii) **Delta_real - Delta_noise** (Con-ReCall-style residual), (iv) Delta_real - Delta_other-dataset. Report hierarchical-bootstrap CIs and paired DeLong tests between conditions.
4. Predictions to check: if the signal is membership, Carlini et al./Tirumala et al. predict it grows with size (CoDeC saw a slight decrease for LLMs). If it is regularity, it may be flat across sizes. Fit harm vs context length (e.g., 0, 64, 128, 256, 384) per size; compare slopes for seen vs unseen. Equal slopes with different intercepts suggests a constant per-dataset fragility; different slopes suggests dilution interacts with membership.
5. Treat "other seen dataset as context" vs "other unseen dataset as context" as a 2x2 (target seen/unseen x context seen/unseen). If seen *context* hurts more than unseen context for the same target, that is a context-content effect, not just dilution.

### E3: Within-series time split (in-domain datasets)

Idea: the same series, trained part vs held-out last H values, removes dataset-level confounds.

1. First, get the exact H per in-domain dataset from the official evaluation config (`scripts/evaluation/configs/in-domain.yaml` in chronos-forecasting; **[unverified that the file has this name]**). H is often shorter than our 64 scored steps, so score only the first H future steps in both arms.
2. Arms: (A) "trained" windows, whose scored future ends at least H steps before the series end; (B) "held-out" windows, whose scored future lies entirely in the last H. The history in (B) was seen; only the future was not. That is fine, because the score is on the future.
3. **Time-drift control (Duan et al. 2024).** Later data differs from earlier data. Add a pseudo-split (C): windows whose future lies in [T-2H, T-H), also trained. Estimate the membership effect as (A vs B) minus (A vs C), a difference-in-differences. Repeat on zero-shot datasets, where neither part was trained: there the A-vs-B difference is pure drift.
4. Caveat: random-window training with min_past 60 means each training-era time point was seen at many offsets, but each was seen unmixed only about 1/3 of the time and was rescaled. The effect may be small; plan the sample size (number of series) for a small paired effect.
5. Statistics: paired per series (Wilcoxon signed-rank on per-series Delta differences), aggregated per dataset, then across datasets with a sign test or bootstrap. This is Maini et al.'s recommended setup (suspect vs same-distribution held-out).

### E4: Controlled contamination by fine-tuning Chronos-T5-small

This is the experiment that can establish causality.

1. **Design.** Take the 14 zero-shot (unseen) datasets. Randomly split them into group A (fine-tuned on) and group B (control). Repeat with 3-5 different random splits, because one split of 14 datasets can be unbalanced on regularity by chance. Within A, also hold out a random half of the *series* (A-held), to measure distribution-level vs sample-level contamination, like CoDeC's transfer experiment.
2. **Training.** Use Chronos's own training code and tokenizer (context 512, prediction 64, random windows, mean scaling). Mix in replay data (TSMixup/KernelSynth or the original seen datasets) so the model does not drift globally. Fix the lr schedule; vary the dose by number of passes over A (e.g., 1, 4, 16 epochs) or by sampling weight.
3. **Checkpoints.** Score at step 0 and several points (log-spaced, e.g., 0, 100, 300, 1k, 3k, 10k). Then optionally continue on replay-only data to test forgetting (Bordt et al.).
4. **Metrics at each checkpoint, for A-train series, A-held series, B, and original seen datasets.** CoDeC Delta_real, Delta_noise, Delta_real - Delta_noise, plain loss, Min-K%++, forecasting error (exploitation, Magar & Schwartz), and TSFMAudit-style adaptation speed (loss drop after a tiny probe fine-tune). This gives a direct comparison of context-based vs fine-tuning-based detectors under the same ground truth.
5. **Primary analysis.** Difference-in-differences: (score_A - score_B) at step t minus at step 0. B absorbs global changes caused by fine-tuning. The p-value is the randomization (permutation) test over dataset assignments, which is exact because the assignment really was random. The dose-response curve (effect vs epochs) is the key figure.
6. **Interpretation.** If Delta_noise (fragility) rises for A but not for B, fragility is causally linked to training exposure. If it doesn't rise, the seen/unseen AUC is likely a regularity confound. If Delta_real - Delta_noise rises, there is a genuine dataset-specific in-context component (CoDeC's original story).
7. Optional arm: fine-tune on augmented versions of A (rescaled, jittered, TSMixup-style mixtures) to mimic how Chronos actually saw its data, and to test robustness to evasion (Dekoninck et al.).

### E5: Mechanistic analysis (cross-attention mass, copy scores, representation shift)

1. **Cross-attention mass by region.** For each decoder layer, head and future step, sum the cross-attention over encoder positions in: context region, own-history region, EOS/first-token (sinks). Use norm-weighted attention (Kobayashi et al.) next to raw weights. Questions: does own-history mass fall with context length at the same rate as the harm (dilution, Nakanishi)? Does it fall *more* for seen datasets? Is there a sink, and does EOS take mass (which would explain why EOS hurt)?
2. **Encoder-side mixing.** Attention rollout (Abnar & Zuidema) from own-history positions back to context positions in the encoder: how much of the target's own representation is built from context before the decoder sees it?
3. **Representation shift.** For own-history encoder positions, compare hidden states with vs without context (cosine distance per position, linear CKA per layer, as in Wiliński et al.). Relate shift size to Delta loglik per sample, and compare seen vs unseen at matched shift. T5 uses bucketed relative position biases, so the own-history positions keep the same relative distances among themselves when context is added; a shift therefore comes from attention to context, not from position change [my inference; check Chronos's T5 config for the bucket settings].
4. **Copy/parroting heads.** (a) Induction test (Olsson et al.): encoder = random token sequence R, teacher-forced decoder = R; score each cross-attention head by attention to the "next position after the match". (b) Sharp-head identification by attention entropy and the stable rank of W_Q W_K^T (Bao et al. 2026). (c) On real foreign context, measure how much of these heads' mass goes into the *context* region, especially onto motifs similar to the target's recent values (mis-copying, Zhang & Gilpin).
5. **Causal tests (Zhang & Nanda).** (i) Mask decoder cross-attention to context positions while keeping the encoder unchanged: removes dilution in the decoder, keeps encoder contamination. (ii) Patch own-history encoder states from the no-context run into the with-context run: removes encoder contamination, keeps decoder dilution. (iii) Ablate the sharp/copy heads and re-measure the seen/unseen gap in fragility. Whichever intervention removes most of the harm (and of the seen/unseen gap) identifies the mechanism.
6. Keep it small: use Chronos-T5-small first (fewer heads), a fixed subset of about 200 windows per dataset, and only conditions no-context / real / noise / own-history.

---

## 10. What I could not verify

- The "0.1% pretraining overlap reduces MAPE by 8-29 points" claim attributed (by a search summary) to Meyer et al. 2025: not found in the fetched HTML.
- Exact TSMixup (alpha, l_min, l_max) and KernelSynth (J, l_syn) values in the Chronos paper: not in the text I fetched.
- The name/location of Chronos's in-domain evaluation config and the H values per dataset.
- Model sizes used in TSFMAudit; Jiang et al.'s exact dose-response results; whether Oren et al. ran controlled duplication experiments (the abstract mentions detection "even when appearing minimally", not a dose curve).
- DeLong 1988, Hanley & McNeil 1982, Demšar 2006, Wang/Smith/Hyndman 2006, Kornblith 2019, Jain & Wallace 2019: well-known references cited from memory and not re-opened. Con-ReCall author list as on arXiv (I confirmed title, venue and formula only).
- I found no paper that applies CoDeC or ReCaLL-type context methods to any time-series model, so our setting appears new (absence of evidence from a search, not proof).
