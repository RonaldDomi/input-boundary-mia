# A2 / A3 / B2: memorization vs model size, data per parameter, repetition, augmentation, own small models

Literature notes for the codec-ts thesis (context-perturbation MIA on Chronos-T5). Written 2026-12-02.

**How the quotes were checked**
- **[PDF]**: copied word for word from text extracted locally with PDFKit. This covers CoDeC, TSFMAudit, Reliability Gap, ReCaLL, Con-ReCall, Carlini 2022 and Kaya and Dumitras 2021.
- **[HTML]**: copied word for word from arXiv HTML I parsed myself. This covers Chronos v3 and TimesFM.
- **[WF]**: taken from a WebFetch extraction of the full-text HTML or abs page. WebFetch passes text through a small model, so check the wording against the paper before using it in the thesis. The numbers were consistent across repeated fetches.
- **UNVERIFIED**: I could not check the item at its source.

**Our results being explained.** Chronos-T5 at 20M, 46M, 200M and 710M parameters gives CoDeC dataset-level AUC of 0.73, 0.76, 0.79 and 0.82. Loss, Min-K% and zlib sit at 0.44–0.53. Min-K%++ reaches 0.56–0.70. CoDeC on text LLMs reaches 99.9% dataset-level AUC.

---

## 0. Key facts that cut across all three hypotheses

1. **CoDeC on text already works at small scale.**
   - Table 1 of CoDeC gives dataset-level AUC of 100.0% for Pythia 410M, RWKV-4 430M and OLMo 1B [PDF, CoDeC p.4].
   - Pythia 410M is smaller than Chronos-T5-Large (710M).
   - Pythia 410M also saw about 740 training tokens per parameter (300B tokens / 405M), against about 42 for Chronos-Large (see §5).
   - So neither "too small" nor "too many tokens per parameter" can explain the text vs time-series gap on its own.
2. **In text, CoDeC scores go down as models get bigger.**
   - CoDeC: "larger models within families show slightly lower CoDeC scores. This trend intensifies at larger scales." [PDF, CoDeC App. A, p.15]
   - Zarzecki et al. 2026 on OLMo 2: "the scores decrease with model size" [PDF, Reliability Gap §5.2, p.10].
   - **Our time-series AUC goes the other way: it rises with size.**
3. **In text, sample-level MIA AUC rises with size, but only slightly.**
   - ReCaLL Table 2 (MIMIR, Pythia 160M → 12B), average over domains [PDF, ReCaLL p.5]:

     | Method | 160M | 12B |
     |---|---|---|
     | Loss | 52.1 | 54.9 |
     | Min-K%++ | 52.4 | 58.5 |
     | ReCaLL | 53.3 | 56.5 |

   - Our TS loss baseline (0.44–0.53) is therefore no worse than loss on text MIMIR. **The real gap is in CoDeC: text dataset-level AUC is about 1.0, ours is 0.73–0.82.**
4. **Chronos does not show each real series equally often.**
   - TSMixup picks a dataset uniformly at random, "n ∼ 𝒰{1,N_d} ⊳ sample a dataset index" [HTML, Chronos App. A, Alg. 1].
   - As a result, exposure per observation differs by more than four orders of magnitude between training datasets (§5.2).
   - Plain (unmixed) original windows appear only through the k=1 case: "original time series are adequately represented since they are included in the TSMixup augmentations with probability 1/3" [HTML, Chronos §5.2].
5. **A directly relevant, very recent time-series paper exists (posted 25 Nov 2026).**
   - Yang, Sehgal and Bayati, "How much does pretraining contamination help time series foundation models?" (arXiv 2611.35071).
   - **Chronos result:** across 4 Chronos checkpoints, in-corpus windows were harder to forecast, not easier. Loss-based detectors give AUROC 0.48–0.50.
   - **Exposure:** a specific 576-step window is shown unmixed "only about 0.0018 times, or once in 551".
   - **Planted copies:** exact copies become detectable after 8–80 exposures.
   - **Size:** Chronos 709M memorizes faster than 46M.
   - **Near-duplicates and blends:** in Chronos these do not pass the detection tests (only a weak blend signal at 320 exposures, with specialised detectors).
   - Details in A3/B2. This is the closest prior work to B2 and has to be cited.

---

## A2: "Maybe it is the size of the models"

**Verdict: MIXED, medium-high confidence.**
- Size plausibly explains why our AUC rises from 20M to 710M: larger models memorize more per exposure, in text and now also in time series.
- Size cannot explain the gap to text: CoDeC reaches 100% on 410M text models, and its text scores fall with size.
- In Chronos, and in Pythia, size and tokens per parameter change together, because the data and step count are fixed. So A2 and A3 are confounded.

### PRO (bigger models memorize more, so MIA gets easier with size)

| # | Claim | Reference | Where | Quote (≤40 words) | Domain |
|---|---|---|---|---|---|
| P1 | Memorization grows log-linearly with model size | Carlini, Ippolito, Jagielski, Lee, Tramèr, Zhang 2023, *Quantifying Memorization Across Neural Language Models*, ICLR 2023, arXiv 2202.07646 | §4.1, p.4 | "larger models memorize significantly more than smaller models do, with a near-perfect log-linear fit (R2 of 99.8%): a ten fold increase in model size corresponds to an increase in memorization of 19 percentage points." [PDF] | text (GPT-Neo 125M–6B) |
| P2 | It is real memorization, not just better generalization (GPT-2 baseline) | same | §4.1, p.5 | "larger models have a higher fraction of extractable training data because they have actually memorized the data; it is not simply that the larger models are more accurate." [PDF] | text |
| P3 | Larger models memorize faster, before they overfit | Tirumala, Markosyan, Zettlemoyer, Aghajanyan 2022, *Memorization Without Overfitting*, NeurIPS 2022, arXiv 2205.10770 | Abstract; §4–5 | "larger language models memorize training data faster across all settings"; "larger models can memorize a larger portion of the data before over-fitting"; "larger models forget less" (§5) [WF] | text (125M–13B) |
| P4 | Sample-level MIA improves with size | Duan, Suri, Mireshghallah, Min, Shi, Zettlemoyer, Tsvetkov, Choi, Evans, Hajishirzi 2024, *Do Membership Inference Attacks Work on Large Language Models?*, COLM 2024, arXiv 2402.07841 | §3.1 | "MIA performance tends to increase with the target model size... in agreement with prior work." [WF] | text (Pythia 160M–12B) |
| P5 | Dataset-level inference improves with size | Maini, Jia, Papernot, Dziedzic 2024, *LLM Dataset Inference*, NeurIPS 2024, arXiv 2406.06443 | §5.4 | "the success of dataset inference is positively correlated with the number of parameters in the LLMs." [WF] | text |
| P6 | Larger models regenerate more training data at every duplication level | Kandpal, Wallace, Raffel 2022, *Deduplicating Training Data Mitigates Privacy Risks in Language Models*, ICML 2022, arXiv 2202.06539 | §3.2 | "Larger models tend to regenerate more training data across all levels of duplication" [WF] | text (117M–1.5B) |
| P7 | Rare-sequence ("recollection") memorization grows most with size | Prashanth et al. 2025, *Recite, Reconstruct, Recollect*, ICLR 2025, arXiv 2406.17746 | §5.1 | "Recollection grows the most... from 4.49% of the examples memorized in the 70M model, to 11.34% in the 12B model" [WF] | text (Pythia) |
| P8 | Planted benchmark contamination helps bigger models more | Bordt, Srinivas, Boreiko, von Luxburg 2025, *How Much Can We Forget about Data Contamination?*, ICML 2025, arXiv 2410.03249 | §results | "accuracy difference due to contamination is increasing in the number of model parameters" (5 pp at 124M → 20 pp at 1.6B, 4× contamination) [WF] | text, trained from scratch |
| P9 | **Time series:** larger Chronos memorizes planted windows faster | Yang, Sehgal, Bayati 2026, *How much does pretraining contamination help time series foundation models?*, arXiv 2611.35071 | §4.4 | "The 709M checkpoint is faster, with 80% of its cores standing out at 20 exposures" (46M: 40%); "In line with the general finding that larger models memorise more readily" [WF] | **TS (Chronos 46M vs 709M, continued training)** |
| P10 | **Time series:** larger Moirai gains more from leaked eval data | Meyer, Kaltenpoth, Zalipski, Müller 2025, *Time Series Foundation Models: Benchmarking Challenges and Requirements*, arXiv 2510.13654v1 (re-analysis of GIFT-Eval, Aksu et al. 2024, arXiv 2410.10393) | App. B.2 | "Across all horizons, the biggest difference is between MoiraiL and Moirai LeakageL, similar to typical LLM memorization behavior, when large models better memorize pre-train data than smaller models." [WF] | **TS (Moirai S/B/L)**. Caveat: the two Moirai versions were also trained on different corpora (LOTSA vs GIFT-Eval pretrain), so this is confounded |
| P11 | **Time series:** stronger provenance signal for larger Chronos | Han, Qu, Du, Li, Chen 2026, *TimeCanary*, arXiv 2612.00890 | Table 8, §4.1 | Chronos-large reaches a win rate of 0.99 vs 0.95 for smaller variants, but "fails the base-neutrality check" [WF] | TS (continued pretraining) |
| P12 | Chronos training loss falls as the model grows, so larger models fit their training data better | Ansari et al. 2024, *Chronos: Learning the Language of Time Series*, TMLR 2024, arXiv 2403.07815 | §5.6 "Model size" | "Unsurprisingly, the training loss improves with the model capacity, as shown in Figure 7a." [HTML] | TS |
| P13 | Data watermarks are stronger on larger models when data is fixed | Wei, Wang, Jia 2024, *Proving membership in LLM pretraining data via data watermarks*, ACL 2024 (Findings per S2: UNVERIFIED which track), arXiv 2402.10892 | scaling section | "Watermarks are stronger on larger models, when training on a fixed amount of data." [WF] | text, from scratch (70M–410M) |

### AGAINST (size is not the explanation, or bigger can mean less detectable)

| # | Claim | Reference | Where | Quote | Domain |
|---|---|---|---|---|---|
| C1 | **CoDeC is already perfect at 410M parameters** | Zawalski et al. 2025, *Detecting Data Contamination in LLMs via In-Context Learning* (CoDeC), arXiv 2510.27055 (venue UNVERIFIED) | Table 1, p.4 | "Pythia 410M 100.0% … RWKV-4 430M 100.0% … OLMo 1B 100.0%" (CoDeC dataset-level AUC column) [PDF] | text |
| C2 | **CoDeC scores fall as text models grow** | same | App. A "Larger models use less memorization", p.15 | "While results remain consistent across architectures and sizes, larger models within families show slightly lower CoDeC scores. This trend intensifies at larger scales." [PDF] | text |
| C3 | Same, in the authors' own explanation | same | App. C.7, p.25 | "Larger models are known to generalize better and thus rely less on memorization. We conjecture that, regardless of overlap between training data and benchmarks, large models depend more on generalization, resulting in lower contamination scores." [PDF] | text |
| C4 | Independent replication: CoDeC falls with size and does not separate train and test splits | Zarzecki, Dubiński, Cygert 2026, *The Reliability Gap in Benchmark Auditing*, arXiv 2606.03305 | §5.2, Fig. 2; §5.4 | "Instead, the scores decrease with model size"; "train and test splits of the same corpus score nearly identically." [PDF] | text (Pythia, OLMo 2, ≤27B) |
| C5 | Under compute-optimal training, MIA vs size is non-monotonic | Hayes et al. 2025, *Exploring the limits of strong membership inference attacks on large language models* (earlier title: *Strong Membership Inference Attacks on Massive Datasets and (Moderately) Large Language Models*), NeurIPS 2025, arXiv 2505.18773 | model-size section | "The 85M model shows the highest AUC=0.699, followed by the 302M (AUC=0.689). The 489M model exhibits the lowest success (AUC=0.547)." [WF] | text, >4,000 GPT-2-like models trained from scratch at 20 tokens/param |
| C6 | Architecture matters as much as size: the encoder-decoder T5 memorizes about 10× less than causal LMs of similar size | Carlini et al. 2023 (P1) | §5.1, p.8 | "the absolute memorization in masked models is an order of magnitude lower than for comparably sized causal language models. For example, the 3B parameter T5-XL model memorizes 3.5% of sequences repeated 100 times, whereas the GPT-Neo 2.7B model memorizes 53.6%" [PDF] | text. Relevant because Chronos is T5-based, though its objective is seq2seq forecasting, not span masking (our inference) |
| C7 | Small models trained on huge data barely memorize, so the issue is size *and* data, not size alone | Meeus, Shilov, Faysse, de Montjoye 2024, *Copyright Traps for LLMs*, ICML 2024, arXiv 2402.09363 | §5.1 | "Our 1.3B model has been trained on 4TB on data, while for instance LLaMA 7B… contains 6 times as many parameters while trained on a dataset of a similar size" [WF]. Existing document-level MIAs reach AUC 0.513/0.524 on it, vs 0.86/0.88 reported on larger models | text |
| C8 | Moirai: model size and performance are only loosely related at fixed data | Woo et al. 2024, *Unified Training of Universal Time Series Forecasting Transformers* (Moirai), ICML 2024, arXiv 2402.02592 | §results | "The relationship between performance and model size is tenuous in this setting, however, this does not constitute strong evidence against the potential of scaling, since these results are based on models trained on a fixed dataset size and settings." [WF] | TS |

### Synthesis for A2
- **Direction.** Rising AUC with size in Chronos matches the general rule that larger models memorize faster (P1–P3, P9).
- **Size alone fails on three counts.**
  - CoDeC reaches 100% at 410M in text (C1).
  - CoDeC's text trend with size is *negative* (C2–C4).
  - Under compute-optimal training (C5), size alone does not decide MIA success.
- **What the opposite trends may mean (hypothesis).**
  - On text, CoDeC mostly picks up dataset-level "priors" (style and template cues) that small models rely on more.
  - On time series, CoDeC may pick up specific memorized windows or series, a signal that grows with capacity (P9).
  - This could be tested in the B2 model organism.
- **Confound.** Chronos-T5 sizes share the same 200K steps × 256 sequences. Size and tokens per parameter are perfectly confounded: 1,475 tokens/param for Mini vs 42 for Large (§5). The same holds for Pythia (all sizes trained on 300B tokens).

---

## A3: "Maybe time-series models need more tokens per parameter?"

**Verdict.**
- **As literally stated: CONTRADICTED, high confidence.** More tokens per parameter *reduces* memorization and MIA success. It does not increase it.
- **Our counter-hypothesis (TSFMs are data-rich relative to parameters, plus heavy augmentation, so few original windows are seen verbatim, so little exact memorization, so a weak MIA): MIXED, partly supported, medium confidence.**
  - Strong support for *sample-level and exact* memorization (Yang 2026).
  - Weaker for *dataset-level* CoDeC, because:
    - (a) Chronos-Large has far fewer tokens per parameter than Pythia-410M, where CoDeC is perfect.
    - (b) Dataset-uniform sampling gives small datasets very high exposure.
    - (c) In text, CoDeC catches distribution-level priors that form early and survive augmentation.

### PRO for "more data per parameter / less repetition / augmentation leads to less memorization and a weaker MIA"

| # | Claim | Reference | Where | Quote | Domain |
|---|---|---|---|---|---|
| P1 | MIAs fail on LLMs because of big data and about one epoch | Duan et al. 2024 (A2-P4) | Abstract; §3.2.1 | "the combination of a large dataset and few training iterations" … "Current state-of-the-art pretrained LLMs are trained with billions and trillions of tokens… larger pretraining datasets lead to better generalization" [WF] | text |
| P2 | More epochs raise MIA performance (Datablations suite) | Duan et al. 2024 | §3.2.1 | "Increasing the number of effective epochs corresponds to an increase in attack performance." [WF] | text |
| P3 | MIA peaks early in training, then declines as more tokens are seen | Duan et al. 2024 | §3.2.1 | "MIA performance generally starts as near-random, then rapidly increases within the next few thousand steps, before decreasing across successive checkpoints" [WF] | text (Pythia-dedup 12B) |
| P4 | Contamination is forgotten when training goes well past Chinchilla | Bordt et al. 2025 (A2-P8) | abstract / results | "Even 144 times of contamination can be forgotten if the training data is scaled beyond five times Chinchilla, a regime characteristic of many modern LLMs." [WF]; "accuracy difference is decreasing in the number of training tokens" [WF] | text, from scratch 124M–1.6B at 1×–15× Chinchilla |
| P5 | Two epochs on half the data give a stronger MIA than one epoch on all of it | Hayes et al. 2025 (A2-C5) | multi-epoch section | "For the 2-epoch model, we observe a significant increase in MIA vulnerability: AUC=0.744, which is higher than 1 epoch (AUC=0.620)." [WF] | text |
| P6 | Duplication drives memorization log-linearly; strings seen a few times are rarely regurgitated | Carlini et al. 2023 | §4.2, p.5 | "While models rarely regurgitate strings that are repeated only a few times, this probability increases severely for highly duplicated strings." [PDF] | text |
| P7 | MIA is near chance on sequences seen once; superlinear effect of duplication | Kandpal et al. 2022 | §3.1; §4 | "a sequence that is present 10 times in the training data is on average generated ∼1000× more often than a sequence that is present only once"; "for generated sequences only found once in the training data, all three scores yield classifiers that are close to chance" [WF] | text |
| P8 | Deduplication lowers MIA | Duan et al. 2024; Biderman et al. 2023 (App. B: dedup Pythia trained ≈1.5 epochs, "memorization is decreased… albeit slightly"); Lee et al. 2022 (ACL 2022, arXiv 2107.06499: dedup models "emit memorized text ten times less frequently") | §3.1; App. B; abstract | "deduplication of the training data reduces MIA performance" (Duan) [WF] | text |
| P9 | Small model plus 3T tokens means detection needs about 1,000 repetitions of long sequences | Meeus et al. 2024, Copyright Traps | §5.2 | "short and medium-length synthetic sequences repeated a significant number of times (100) do not help the membership inference" [WF]; 100-token traps repeated 1,000× reach AUC 0.748 | text (CroissantLLM 1.3B, 3T tokens, about 2,300 tokens/param) |
| P10 | Data seen early in training is forgotten | Jagielski et al. 2023, *Measuring Forgetting of Memorized Training Examples*, ICLR 2023, arXiv 2207.00099 | abstract | "examples seen early when training with extremely large datasets - for instance those examples used to pre-train a model - may observe privacy benefits at the expense of examples seen later." [WF] | image, speech, text |
| P11 | **Time series: Chronos rarely shows any specific window verbatim** | Yang et al. 2026 | App. K | "Each day of a USHCN record appears unmixed in about 1.2 training crops and inside blends in about 6." "A particular 576-day window, however, is presented exactly, as one aligned crop, only about 0.0018 times, or once in 551." [WF] | **TS (Chronos)** |
| P12 | **Time series: loss-based detectors are at chance on Chronos membership** | Yang et al. 2026 | §4.1 | "The four loss-based scores give AUROCs between 0.48 and 0.50 on both checkpoints, every interval contains 0.50." [WF] | **TS**. Matches our 0.44–0.53 |
| P13 | **Time series: in-corpus windows were not easier** | Yang et al. 2026 | abstract | Across four Chronos checkpoints in-corpus windows "proved more difficult, not easier"; the adjusted membership gap is "below 5.2% of token cross-entropy" [WF, abstract paraphrase] | TS |
| P14 | **Time series: augmented copies (near-duplicates, blends) do not register in Chronos** | Yang et al. 2026 | §4.2–4.4 | Chronos 46M/709M: exact copies detectable at 20–40 exposures, near-duplicates (ρ=0.99) and blends not passing the tests; only a weak blend signal at 320 exposures [WF] | **TS**. TimesFM did pass for near-duplicates and blends, so the effect depends on the family |
| P15 | **Time series: static loss is unreliable because smooth seasonal series are easy anyway** | Li, Xie et al. 2026, *TSFMAudit*, arXiv 2605.26161 | §1, p.2 | "a smooth seasonal series may also yield loss far below the normal generalization level even when the model has never seen it before, making static loss or perplexity-style criteria unreliable" [PDF]. Raw-loss baseline AUROC 0.528 (Table 2) [PDF] | TS (6 TSFMs) |
| P16 | Mixup was designed against memorization; Chronos cites that motivation | Chronos §4.1 | §4.1 | Mixup "generates convex combinations of random image pairs and their labels from the training dataset, which alleviates issues such as memorization and overfitting in deep learning models." [HTML] | TS / vision |
| P17 | Strong augmentation does reduce MIA, but only when it costs accuracy (it resembles fewer epochs) | Kaya & Dumitras 2021, *When Does Data Augmentation Help With Membership Inference Attacks?*, ICML 2021, PMLR 139:5345–5355 | §1, p.2 | "applying high-intensity augmentation to mitigate MIAs resembles reducing the number of iterations (epochs) a model is trained for." [PDF] | vision |
| P18 | Chronos is still under-trained: performance keeps improving with more steps, so it is not in an overfitting regime | Chronos §5.6 "Training steps" | §5.6 | "the downstream model performance improves over the course of training, both on in-domain and zero-shot benchmarks. This suggests that performance of the larger models (Base and Large) can potentially be improved by training them for longer." [HTML] | TS |
| P19 | Time-series data is scarce compared with text, so TSFMs lean on augmentation and synthetic data | Chronos §6.3 | §6.3 | "in contrast to NLP, high-quality public time series data remains limited." [HTML] | TS |

### AGAINST (data per parameter and augmentation do not explain the weak time-series CoDeC)

| # | Claim | Reference | Where | Quote | Domain |
|---|---|---|---|---|---|
| C1 | The literal A3 is wrong: memorization grows with *fewer* tokens per parameter (P4, P5, P9 above). "Needing more tokens per parameter" would make the MIA *harder* | Bordt 2025; Hayes 2025; Meeus 2024 | see above | n/a | text |
| C2 | **CoDeC works at high tokens per parameter in text.** Pythia-410M saw about 740 tokens/param (300B tokens; "all models were trained on the same data in the same order", Pythia §2 [WF]) and gets CoDeC AUC 100% | Biderman et al. 2023, *Pythia*, ICML 2023, arXiv 2304.01373; CoDeC Table 1 | Pythia §2; CoDeC p.4 | "Pythia 410M 100.0%" [PDF] | text |
| C3 | CoDeC's signal settles after about 2% of training, so it does not need many repetitions | CoDeC | §3.2, p.5 | "The key shift occurs between 1k and 10k steps, which makes just about 2% of the full training." [PDF]; App. C.4: "Already after 10k training steps (about 2% of the full training), the contamination scores have nearly converged to their final values." [PDF] | text (OLMo 7B) |
| C4 | CoDeC targets dataset-level priors, not verbatim strings | CoDeC | App. A.4, p.15 | "These priors are not limited to exact string memorization but cover a wide range of cues, such as stylistic patterns, characteristic vocabulary, or common structural templates." [PDF] | text |
| C5 | CoDeC survives augmentation in text | CoDeC | §3.3, p.6 | "Even finetuning only on parts of the samples or otherwise augmented text drove the CoDeC scores high on the original MMLU. Importantly, this demonstrates that CoDeC cannot be cheated by simple data augmentations." [PDF] | text (fine-tuning) |
| C6 | Augmentation that keeps accuracy does not protect against MIA | Kaya & Dumitras 2021 | Abstract | "We find that applying augmentation to increase the model's utility does not mitigate the risk and protection comes with a utility penalty." [PDF]. Chronos TSMixup does keep accuracy ("similar in-domain performance", §5.6 [HTML]) | vision |
| C7 | Augmentation-aware attacks recover membership | Yu, Zhang, Chen, Yin, Liu 2021, *How Does Data Augmentation Affect Privacy in Machine Learning?*, AAAI 2021 (per paper header; arXiv 2007.10567 later retitled *Membership Inference with Privately Augmented Data Endorses the Benign while Suppresses the Adversary*) | Abstract | "the privacy risk of models trained with data augmentation could be largely underestimated" [WF]; set-level attack on k=10 augmentations: 70.1% vs 61.9% for the best earlier attack [WF] | vision. Caveat: Kaya & Dumitras found such attacks "often perform similarly or worse than the powerful attack, especially when applying augmentation with high intensities" [PDF, §4] |
| C8 | Fuzzy duplicates still count toward memorization | Shilov, Meeus, de Montjoye, *The Mosaic Memory of Large Language Models*, Nature Communications (per S2), arXiv 2405.15523 | §2 | "fuzzy duplicates with 10% of their tokens replaced contribute between ρ=0.50 and ρ=0.60 of an exact duplicate's impact" [WF] | text. Partly contradicted for Chronos by Yang P14 |
| C9 | **Chronos exposure is very uneven, so small in-domain datasets are heavily repeated** | Chronos Alg. 1 (dataset index sampled uniformly), Table 3 of dataset sizes; my calculation in §5.2 | App. A | "n ∼ 𝒰{1,N_d} ⊳ sample a dataset index" [HTML] | TS. Benchmark-I datasets such as Electricity, M4, Taxi and KDD Cup get roughly 40–600 exposures per observation (mostly inside blends, about 1/6 unmixed). That is well above the 8–80 exposures at which Yang et al. detect exact copies |
| C10 | **TSFMs are less over-trained than LLMs if you count tokens per parameter** | Chronos §5.2 numbers; TimesFM §; Edwards et al. 2024 caveat | §5.2 | Chronos-Large processed about 42 tokens/param in total (≤29.5B tokens / 710M), about 2× Chinchilla's 20 and far below Pythia-410M (about 740) or CroissantLLM (about 2,300). Caveat from Edwards et al.: "treating a single floating point number on a similar footing to a language token is not necessarily a good comparison; language tokens can contain significantly more semantic meaning." [WF] | TS |
| C11 | Small, data-scarce forecasting models overfit, the opposite of "data-rich" | Shi, Ma, Ma, Li 2024, *Scaling Law for Time Series Forecasting*, NeurIPS 2024, arXiv 2405.15124 | Fig. 2 caption | "When data is scarce, a large model may lead to overfitting, as observed with ModernTCN on ETTm1" [WF] | TS (from scratch, single dataset) |
| C12 | **Time series from scratch: MIAs work well with small training populations** | Johansson, Olsson, Nilsson, Östman, Hoseini 2025, *Privacy Risks in Time Series Forecasting: User- and Record-Level Membership Inference*, arXiv 2509.04169 | Abstract | "forecasting models are vulnerable, with user-level attacks often achieving perfect detection… vulnerability increases with longer prediction horizons and smaller training populations, echoing trends observed in large language models." [WF] | TS (LSTM, N-HiTS) |

### Synthesis for A3
- **Restate the hypothesis.** Write it as "TSFMs are trained in a regime of many samples per parameter, low verbatim repetition and heavy augmentation, which suppresses exact-sequence memorization". The original "TS needs more tokens per parameter" has the sign backwards.
- **Evidence for the sample level is now strong.** Yang et al. 2026 show this regime directly for Chronos:
  - windows are seen verbatim about once in 551 times
  - loss-based detection is at chance
  - near-duplicates and blends are not detectable.
- **The dataset level is open.** CoDeC in text measures fast-forming distribution priors (C3–C5).
  - Our Chronos CoDeC AUC of 0.73–0.82 is well above the sample-level baselines.
  - This is consistent with CoDeC picking up a weaker distribution-level prior. The weakness could come from mixing across datasets, mean scaling, or less distinctive "style" between time-series datasets.
  - Whether augmentation or per-dataset exposure drives it cannot be settled from the literature. That is what B2 is for.
- **Free test with existing data.** Under Chronos's dataset-uniform sampling, member datasets differ in exposure per observation by orders of magnitude (§5.2).
  - Correlate per-dataset CoDeC score (or member-vs-non-member gap) with estimated exposure.
  - A positive correlation would support repetition/exposure as the driver.

---

## B2: "Maybe we need smaller models, to show this by having them memorize the data"

**Verdict.**
- **"Smaller models memorize more": CONTRADICTED, high confidence.** At equal exposure, smaller models memorize less and more slowly (A2-P1, P3, P9). Small models only "memorize" when given little data and many epochs, and then it is the *data regime*, not the size, doing the work.
- **The model-organism design (small Chronos-like models, planted members at controlled repetitions, augmentation on/off, a size sweep): SUPPORTED, high confidence.**
  - It is the standard method in the text literature.
  - In time series it exists only as continued pretraining of released checkpoints (Yang 2026; TimeCanary 2026).
  - No study yet trains TSFMs from scratch with planted members and evaluates a context-perturbation MIA. That is a clear gap.

### PRO (controlled training and injection studies are feasible and informative)

| # | What they did (design precedent) | Reference | Where | Quote / numbers | Domain |
|---|---|---|---|---|---|
| P1 | Injected trap sequences of 25/50/100 tokens at **1, 10, 100, 1,000** repetitions into real pretraining | Meeus et al. 2024, Copyright Traps (ICML 2024) | §4–5 | 100 tokens × 1,000 repetitions: AUC 0.748; 50 × 100: 0.521. Higher-perplexity traps are memorized more (r=0.715) [WF] | text, 1.3B |
| P2 | Benchmark data planted **4/12/32/144×** into models trained from scratch, sizes **124M–1.6B**, data **1×–15× Chinchilla** | Bordt et al. 2025 | setup | "Even 144 times of contamination can be forgotten if the training data is scaled beyond five times Chinchilla" [WF] | text |
| P3 | Data watermarks; models trained from scratch at **70M on 100M tokens up to 410M on 12B tokens** | Wei et al. 2024 | §scaling | "Watermarking more documents increases the effect size", gains taper after about 200 documents; "As the dataset grows larger, the loss on the random sequence watermarks increases, translating to a weaker detection strength." [WF] | text |
| P4 | Over 4,000 GPT-2-like reference models **10M–11B**, LiRA with 64 IN / 64 OUT references, Chinchilla 20 tokens/param, epoch sweep | Hayes et al. 2025 | setup | "Samples seen later in training tend to be more vulnerable" and "vulnerable sequences tend to be longer" [WF] | text |
| P5 | Counterfactual memorization: **400 models per dataset**, each on a random 25% subset, about 112M params (T5-base-sized decoder), 60 epochs | Zhang, Ippolito, Lee, Jagielski, Tramèr, Carlini 2023, *Counterfactual Memorization in Neural Language Models*, NeurIPS 2023, arXiv 2112.12938 | §3–5 | "Examples with a large number of near-duplicates have smaller memorization scores" (Pearson −0.39); "The overall amount of memorization grows consistently with the number of epochs of training" [WF] | text |
| P6 | Randomized membership by coin flip, with a twin reference model differing only in the swapped documents | Banaei, Shahzad, Maguire, Chiesa, Kostić 2026, *From Training Exposure to Membership Evidence: A Controlled Study of OLMo 2*, arXiv 2610.41732 | abstract | Reference ratio AUC 0.767 but 3.8% TPR at 1% FPR; "Collection-level detection proved more reliable, achieving 80% statistical power with paired comparisons"; reference-free methods stayed "within 0.07 of chance" [WF] | text, 1B mid-training (50B tokens) |
| P7 | The SoK recommends injection with varying repetitions and randomized splits | Meeus, Shilov, Jain, Faysse, Rei, de Montjoye 2025, *SoK: Membership Inference Attacks on LLMs are Rushing Nowhere (and How to Fix It)*, SaTML 2025, arXiv 2406.17975 | quoted via S2 citation context of Carlini 2022 | "As it is well established that repeated sequences are memorized more [12], [44], injecting sequences with a varying number of repetitions would provide an MIA evaluation setup across multiple regimes of LLM memorization." [S2 context] | text |
| P8 | **Time series:** planted windows at **k∈{1,2,4,8,16,32} copies × 10 epochs** (up to 320 exposures); exact, near-duplicate (ρ=0.99) and blend (core weight 0.3–0.7) arms; continued training of 6 checkpoints from 4 families | Yang et al. 2026 | §4.2; App. H | Exact copies detectable after 8–80 exposures. "Copies within one pass count for more than repeated passes, which would matter for pretraining, where duplicated data appears several times within its single pass." Caveat: planted copies were 19.1% of a 9,890-window corpus, so the thresholds are lower than in real pretraining [WF] | **TS** |
| P9 | **Time series:** randomized secret marks, paired training, continued pretraining (8,000 steps, lr 5e-5) | Han et al. 2026, TimeCanary | §3.1, §4.2 | "Chronos retains paired support at the planned 5% share, while the exploratory share sweep shows weakening preference as exposure falls" [WF] | TS |
| P10 | Small models trained from scratch on fewer than 500 series can exploit leaked temporal correlation | Meyer et al. 2026 (arXiv 2510.13654v3) | §3 | "If a small transformer trained from scratch on fewer than 500 series can exploit temporal correlation for a measurable advantage, production-scale TSFMs trained on millions of series are likely more susceptible" [WF] | TS |
| P11 | Chronos training is reproducible: code and configs are public (T5-efficient-{tiny,mini,small,base,large}, random init, 200K steps, 9:1 TSMixup:KernelSynth) | chronos-forecasting repo, `scripts/training/configs/chronos-t5-small.yaml` | config file | `probability: [0.9, 0.1]`, `max_steps: 200_000`, `per_device_train_batch_size: 32`, `random_init: true`, `shuffle_buffer_length: 100_000` [verified via curl] | TS |
| P12 | Small models do memorize when data per parameter is small: ReCaLL-style MIA AUC rises with epochs; MIA near-perfect at user level for small TS forecasters | Duan 2024 (Datablations); Johansson et al. 2025 | see A3 | see A3-P2, A3-C12 | text / TS |

### AGAINST (risks and limits of the "small models" route)

| # | Claim | Reference | Quote / note | Domain |
|---|---|---|---|---|
| C1 | Smaller models memorize *less* per exposure, so shrinking the model alone works against the goal | Carlini 2023; Tirumala 2022; Yang 2026 (46M slower than 709M) | see A2 | text / TS |
| C2 | Small-model results may not transfer to large models: memorization in small models predicts large-model memorization poorly | Biderman, Prashanth et al. 2023, *Emergent and Predictable Memorization in Large Language Models*, NeurIPS 2023, arXiv 2304.11158 | Using 1.4B to predict 12B: "recall of 0.554 when trying to forecast the behavior of a model an order of magnitude larger" [WF]; App. B: "Pythia-12B has memorized 1.62% of sequences" [WF] | text |
| C3 | Within-family results do not generalize across hyperparameters or data | Biderman et al. 2023, §7 | "unclear if results generalize to models trained with different hyperparameters or different data" [WF] | text |
| C4 | Fine-tuning or continued-training thresholds are optimistic compared with pretraining | Yang et al. 2026, limitation | "our thresholds are lower than those that would apply in pretraining" [WF] | TS |
| C5 | A model organism that is too favourable (many epochs, high contamination share) trivially gives AUC near 1 and says little about deployed TSFMs. CoDeC already shows fine-tuned models near 100% | CoDeC §3.3 | "Finetuned models approach 100% CoDeC score on all datasets." [PDF] | text |
| C6 | CoDeC has known adversarial failure modes, e.g. highly duplicated or near-identical datasets give low scores | CoDeC App. A.3 | "a dataset containing 1,000 identical (or near-identical) samples produces low CoDeC scores regardless of training exposure." [PDF] | text. Relevant if planted members are many near-copies of one series |
| C7 | MIA success and extractable memorization are different signals, so planting for "memorization" may not move the MIA in step | Hayes et al. 2025 | "the success of a strong MIA on a given member does not necessarily imply" generation of that sample [WF] | text |

---

## Citation-context findings (Semantic Scholar `contexts`, free alternative to scite)

These are sentences in which other papers cite the central works. Calls were made on 2026-12-02.

**CoDeC (arXiv 2510.27055), 10 citing papers**
- *Uncovering the Tells* (2026) reads CoDeC's signal as *verbatim-prior disruption*, which is in tension with CoDeC's own "distribution priors" claim:
  > "this interference is instead consistent with the disruption of exact-match verbatim priors (Xie et al., 2024; Zawalski et al., 2026)."
  > "introducing context actively interferes with these priors … capturing the memorization signal"
- Same paper, document level:
  > "LCS separates seen from unseen less sharply than at the dataset level (mean AUC 0.780 vs. 0.952) … CoDeC is ahead on both metrics (0.856 and 0.350)"
  - So CoDeC at document level on text is about 0.86 AUC, close to our *dataset-level* TS numbers.
- *The Reliability Gap* (2026):
  > "CoDeC [27] provides a valuable coarse-grained signal—effectively separating pre-training sources from held-out tasks in aggregate."
- **Implication for A3.** If CoDeC relies on exact-match priors (Tells), Chronos's mixing and rescaling should weaken it, which supports A3. If it relies on distribution priors (CoDeC authors), it should not.

**Carlini et al. 2022/2023 (2202.07646), 1,000+ citing contexts, filtered**
- Most citers repeat the size, repetition and context triad, e.g.:
  > "memorization depends on model size and repetition (Tirumala et al., 2022; Carlini et al., 2023)"
- Tab-MIA (2025) extends the trend to non-text tabular data:
  > "increased model size correlates with greater leakage under MIAs"
- Bordt et al. (2024, citing):
  > "we find a clear scaling in the number of repetitions, where more frequently repeated observations exhibit stronger overfitting"
- Mosaic memory (2024, citing):
  > "having two fuzzy duplicates in the training data with 10% of the original tokens replaced yields higher memorization in the than one exact repetition."
  - Wording as in the S2 snippet.
- No citing sentence found that applies Carlini's scaling laws to time-series models. **That is a gap.**

**Duan et al. 2024 (2402.07841), 270 citing papers**
- Overwhelmingly cited for "large data plus about one epoch leads to near-chance MIA", e.g.:
  > "MIAs against LLMs initially showed limited success on pre-training data … attributed to massive datasets, few epochs, and fuzzy boundaries"
- One citer notes the size caveat:
  > "they also observed that MIA performance tends to increase with model…"
  - *When do MIAs succeed?*, 2026; the snippet is truncated in S2.
- Unlocking Post-hoc DI (2025):
  > "Duan et al. (2024) show that MIAs perform better with more training epochs."

**Chronos (2403.07815), 1,394 citing contexts**
- Searched for memoriz, membership and repeat: no citing paper discusses memorization or membership in Chronos.
- Only SEMPO (2025) mentions:
  > "large Transformer architectures with numerous parameters to memorize the heterogeneous input patterns across diverse domains"
- The S2 index for late-2026 papers (Yang 2026, TimeCanary 2026) is probably not complete yet.

---

## 5. TSFM training facts

### 5.1 Table

| Model | Params | Training data volume | Steps × batch (tokens/points seen) | Epochs / repetition | Augmentation | Synthetic share | Dedup / sampling | Source |
|---|---|---|---|---|---|---|---|---|
| **Chronos-T5** (Mini/Small/Base/Large) | 20M / 46M / 200M / 710M; vocab 4,096 | 28 datasets, about 890K series, about 84B observations; 10M TSMixup series + 1M KernelSynth series (length 1,024) | 200K steps × 256 sequences (ctx 512 + pred 64) gives ≤51.2M windows, ≤29.5B tokens | Per observation very uneven (dataset-uniform sampling, §5.2). Each TSMixup series is drawn about 4.6× (my estimate) with a different random crop | TSMixup: k∼U{1,3}, α=1.5, l∼U{128,2048}, mean-scaled; random windows; mean scaling plus 4,096-bin quantization of [−15, 15] | 10% KernelSynth (9:1 ratio) | No dedup reported. TSMixup samples dataset index uniformly. Last H points of Benchmark-I series held out | Chronos §5.1–5.2, App. A Alg. 1–2, Table 3 [HTML]; config yaml [curl] |
| Chronos-Bolt | tiny 9M … base 205M (UNVERIFIED sizes, HF table) | "nearly 100 billion time series observations" | not published | – | patching (details unpublished) | – | – | HF model card amazon/chronos-bolt-base [curl] |
| Chronos-2 | 120M (plus 28M small) | subset of Chronos and GIFT-Eval pretraining corpora plus large synthetic (TSI, TCM, AR, ETS, KernelSynth, multivariatizers) | ctx 2,048, then 8,192 in post-training | – | synthetic multivariatizers | "we relied entirely on synthetic data" for multivariate/covariate tasks. A synthetic-only model performs "only slightly below" | partial overlap with GIFT-Eval training portions | arXiv 2510.15821 [WF] |
| Moirai 1.0 (S/B/L) | 14M / 91M / 311M | LOTSA: >27B observations, 105 datasets, 9 domains | S: 100K steps; B/L: 1M steps × batch 256; packing (padding 61% → 0.38%) | – | variate subsampling; random concatenation of univariate series into multivariate | none reported | "cap the contribution of each sub-dataset at ε=0.001, before re-normalizing" | arXiv 2402.02592 [WF] |
| TimesFM 1.0 | 17M / 70M / 200M | O(100B) timepoints in training mixture; Wiki pageviews about 300B in raw corpus; Trends about 0.5B; synthetic 3M × 2,048 = 6.1B | 1.5M iterations × batch 4,096 | not stated | none (reversible instance norm only) | 20% synthetic | "80% real data and 20% synthetic, with the real data mixture providing equal weights to the groups: hourly + sub-hourly, daily, weekly, and monthly" [HTML] | arXiv 2310.10688 [HTML/WF] |
| Lag-Llama | about 2.4M (my estimate from App. D; not stated) | 27 datasets, 7,965 series, about 352M windows ("tokens") | batch 256, lr 1e-4, early stopping (patience 50 "epochs" of 100 batches) | multi-epoch | Freq-Mix, Freq-Mask "to reduce overfitting" | – | stratified by number of series | arXiv 2310.08278 [WF] |
| Time-MoE (base/large/ultra) | 113M / 453M / 2.4B total (50M / 200M / 1.1B active) | Time-300B: 309B points | 100K steps × batch 1,024 (about 4M points/step, about 400B points) | about 117B points used ("fixed proportions") | – | includes synthetic domain | data-cleaning pipeline | arXiv 2409.16040, ICLR 2025 [WF] |
| Toto | 151M | 2.36T points, of which 1.59T non-repeated and non-synthetic; 43% observability | not stated | implied repetition ("non-repeated" qualifier) | – | yes (amount not given) | eval from separate staging environment | arXiv 2505.14766 [WF] |
| Scaling-law studies | Edwards et al.: about 1e3–1e8 params, about 8B points, "roughly two epochs" on the full set. Yao et al. (ICLR 2025): about 1e3–1e8 params, about 17B points / 39 datasets (HTML rendering duplicated digits, so treat numbers as approximate) | | | | | | | arXiv 2405.13867; 2410.12360 [WF] |

### 5.2 Exposure estimates for Chronos (my back-of-envelope; verify before citing)

**Tokens processed per parameter.** 200K × 256 × 576 ≈ 29.5B token positions, an upper bound since short series are padded.

| | Mini 20M | Small 46M | Base 200M | Large 710M |
|---|---|---|---|---|
| Tokens processed per parameter | ≈1,475 | ≈641 | ≈147 | ≈42 |
| Unique corpus observations per parameter | ≈4,200 | | | ≈118 |

- For comparison: Pythia (300B tokens) is ≈1,875 / 740 / 25 tokens/param at 160M / 410M / 12B. Chinchilla-optimal is about 20.
- **Chronos-Large is less over-trained per parameter than every Pythia model where CoDeC already reaches 100%.**

**Exposure per observation by dataset.**
- Calibration: Yang et al. estimate about 7.2 appearances per USHCN observation (1.2 unmixed + about 6 blended), with USHCN ≈ 2.35e8 observations.
- With dataset-uniform sampling this gives exposures/obs ≈ 1.7e9 / |D|_obs, with about 1/6 of them unmixed (k=1).

| Dataset | Approx. exposures per observation |
|---|---|
| Weatherbench-hourly (≈7.9e10 obs, about 94% of the corpus) | ≈0.02 |
| Wiki-daily | ≈6 |
| USHCN | ≈7 |
| London Smart Meters | ≈10 |
| Electricity-15min | ≈40 |
| M4-monthly | ≈150 |
| M4-daily | ≈170 |
| Electricity-hourly | ≈200 |
| Taxi-30min | ≈470 |
| KDD Cup 2018 | ≈580 |
| Uber-daily and Brazilian-temperature (series shorter than a window) | 10^4–10^5, if the implementation samples whole short series (UNVERIFIED) |

- **Caveats:** ignores NaN filtering, series shorter than l, and how "sample a time series of length l" is implemented. Windows differ by crop position and mean scaling, so these are *not* verbatim token repeats.
- **Testable prediction:** if repetition drives the TS membership signal, per-dataset CoDeC member scores should rise with these exposure numbers.

---

## Gaps (thesis opportunities)

1. **No paper yet trains TSFMs from scratch with planted members and evaluates a context-perturbation MIA (CoDeC/ReCaLL).** Yang 2026 and TimeCanary 2026 both use *continued training* of released checkpoints with loss or preference tests. Nobody studies dataset-level CoDeC as a function of exposure, size and augmentation.
2. **Exposure heterogeneity in Chronos is a free natural experiment.** Correlate per-dataset CoDeC member signal with the computed exposure (§5.2). It needs no training.
3. **The size trend has opposite signs.** In text, CoDeC falls with size (CoDeC App. A; Reliability Gap); in our TS data it rises. Explaining this (verbatim vs distribution priors; Tells vs CoDeC interpretation) would be a contribution in its own right.
4. **The effect of augmentation on MIA in sequence models is unstudied beyond vision mixup and LLM fuzzy duplicates.** TSMixup blends and mean scaling are a distinctive case. Yang found blends undetectable in Chronos but detectable in TimesFM.
5. **The same-distribution non-member control is missing in TS.** CoDeC cannot separate train and test splits of one corpus (Reliability Gap). A model organism with random series-level membership *within* one source removes the distribution-shift confound (Duan 2024; Maini 2024; Meeus SoK 2025).

## Implications for the B2 model-organism design (based on the precedents above)

- **Architecture.** Use Chronos's own pipeline: T5-efficient, random init, 4,096-bin mean-scale tokenizer, ctx 512 / pred 64, public configs.
  - Sweep at least 3 sizes, e.g. tiny (about 8M), mini (20M), small (46M), so that "larger memorizes faster" can be seen. Yang saw a clear 46M vs 709M difference; Hayes found non-monotonic effects at compute-optimal budgets.
- **Hold tokens per parameter fixed in one arm and data fixed in another.** This breaks the size × tokens/param confound that Chronos and Pythia both carry.
  - Bordt's grid is a template: 1×, 2×, 3×, 7×, 15× Chinchilla.
  - Chronos-Mini corresponds to about 70× Chinchilla in token-count terms, Large to about 2×.
- **Repetitions.** Use a log grid for planted member series/datasets: 1, 4, 16, 64, 256 (optionally 1,000).
  - Meeus used 1/10/100/1,000 and needed 1,000 at 3T tokens.
  - Bordt used 4/12/32/144.
  - Yang used 1–32 copies × 10 epochs, with exact copies detectable at 8–80 exposures.
  - Put copies *within one pass* rather than spreading them across epochs (Yang App. H).
- **Augmentation arms.**
  - (i) none: raw windows, fixed crops
  - (ii) random crop + mean scaling only
  - (iii) full TSMixup (k≤3, α=1.5) + 10% KernelSynth.
  - Optional (iv): members present *only* inside blends, to test the CoDeC App. A.3 / mosaic-memory question.
- **Membership assignment.** Use a coin flip at the series level *within* source datasets, plus whole held-out datasets, so that both sample-level and dataset-level questions can be answered without distribution shift (Banaei 2026; Meeus SoK).
- **Timing.** Record where members appear in training (early vs late). Samples seen later are more vulnerable (Hayes 2025; Jagielski 2023). Duan saw MIA peak early, then decay.
- **Metrics.** Report CoDeC dataset-level AUC, sample-level loss / Min-K%++ / ReCaLL, and TPR at low FPR (Hayes; Banaei). Add a matched-reference ("twin") comparison where affordable.
- **Expected result if A3 holds.** AUC rises with repetitions and model size, falls with tokens per parameter, and falls under TSMixup at matched exposure. CoDeC should be less sensitive to augmentation than verbatim-based scores, if the CoDeC authors' "distribution prior" view is right.

---

## Reference list (deduplicated; all opened unless marked)

1. Ansari, A. F., Stella, L., Turkmen, C., et al. (2024). *Chronos: Learning the Language of Time Series.* TMLR. arXiv:2403.07815 (v3, read in HTML). Code/config: github.com/amazon-science/chronos-forecasting.
2. Amazon. *Chronos-Bolt model card* (huggingface.co/amazon/chronos-bolt-base). Accessed 2026-12-02.
3. Aksu, T., Woo, G., Liu, J., et al. (2024). *GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation.* arXiv:2410.10393. (Main text opened; App. F.2 not readable, so the leakage numbers come via Meyer et al.)
4. Banaei, A., Shahzad, M. S., Maguire, G. Q., Chiesa, M., Kostić, D. (2026). *From Training Exposure to Membership Evidence: A Controlled Study of OLMo 2.* arXiv:2610.41732. (abstract only)
5. Biderman, S., Prashanth, U. S., Sutawika, L., et al. (2023). *Emergent and Predictable Memorization in Large Language Models.* NeurIPS 2023. arXiv:2304.11158.
6. Biderman, S., Schoelkopf, H., Anthony, Q., et al. (2023). *Pythia: A Suite for Analyzing LLMs Across Training and Scaling.* ICML 2023. arXiv:2304.01373.
7. Bordt, S., Srinivas, S., Boreiko, V., von Luxburg, U. (2025). *How Much Can We Forget about Data Contamination?* ICML 2025. arXiv:2410.03249.
8. Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., Zhang, C. (2023). *Quantifying Memorization Across Neural Language Models.* ICLR 2023. arXiv:2202.07646.
9. Das, A., Kong, W., Sen, R., Zhou, Y. (2024). *A decoder-only foundation model for time-series forecasting* (TimesFM). ICML 2024. arXiv:2310.10688.
10. Duan, M., Suri, A., Mireshghallah, N., et al. (2024). *Do Membership Inference Attacks Work on Large Language Models?* COLM 2024. arXiv:2402.07841.
11. Edwards, T. D. P., Alvey, J., Alsing, J., Nguyen, N. H., Wandelt, B. D. (2024). *Scaling-laws for Large Time-series Models.* arXiv:2405.13867.
12. Feldman, V., Zhang, C. (2020). *What Neural Networks Memorize and Why: Discovering the Long Tail via Influence Estimation.* NeurIPS 2020. arXiv:2008.03703. (abstract only; background for the long-tail view)
13. Han, W., Qu, L., Du, Z., Li, H. H., Chen, Y. (2026). *TimeCanary: Randomized Training Data Attribution for Time Series Foundation Models.* arXiv:2612.00890.
14. Hayes, J., Shumailov, I., Choquette-Choo, C. A., et al. (2025). *Exploring the limits of strong membership inference attacks on large language models* (v1 title: *Strong Membership Inference Attacks on Massive Datasets and (Moderately) Large Language Models*). NeurIPS 2025. arXiv:2505.18773.
15. Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). NeurIPS 2022. arXiv:2203.15556. (abstract: "for every doubling of model size the number of training tokens should also be doubled"; the ≈20 tokens/param figure is derived from 70B params / 1.4T tokens, which is not verified in the full text: UNVERIFIED)
16. Jagielski, M., Thakkar, O., Tramèr, F., et al. (2023). *Measuring Forgetting of Memorized Training Examples.* ICLR 2023. arXiv:2207.00099.
17. Johansson, N., Olsson, T., Nilsson, D., Östman, J., Hoseini, F. (2025). *Privacy Risks in Time Series Forecasting: User- and Record-Level Membership Inference.* arXiv:2509.04169. (abstract only; the HTML returned 404)
18. Kandpal, N., Wallace, E., Raffel, C. (2022). *Deduplicating Training Data Mitigates Privacy Risks in Language Models.* ICML 2022. arXiv:2202.06539.
19. Kaya, Y., Dumitras, T. (2021). *When Does Data Augmentation Help With Membership Inference Attacks?* ICML 2021, PMLR 139:5345–5355.
20. Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., Carlini, N. (2022). *Deduplicating Training Data Makes Language Models Better.* ACL 2022. arXiv:2107.06499. (abstract only)
21. Li, H., Xie, S., Shen, L., et al. (2026). *TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models.* arXiv:2605.26161.
22. Maini, P., Jia, H., Papernot, N., Dziedzic, A. (2024). *LLM Dataset Inference: Did you train on my dataset?* NeurIPS 2024. arXiv:2406.06443.
23. Meeus, M., Shilov, I., Faysse, M., de Montjoye, Y.-A. (2024). *Copyright Traps for Large Language Models.* ICML 2024. arXiv:2402.09363.
24. Meeus, M., Shilov, I., Jain, S., Faysse, M., Rei, M., de Montjoye, Y.-A. (2025). *SoK: Membership Inference Attacks on LLMs are Rushing Nowhere (and How to Fix It).* SaTML 2025. arXiv:2406.17975. (abstract plus one S2 citation-context sentence)
25. Meyer, M., Kaltenpoth, S., Zalipski, K., Müller, O. (2025/2026). *Time Series Foundation Models: Benchmarking Challenges and Requirements* (v1) / *Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges* (v3). arXiv:2510.13654.
26. Muennighoff, N., Rush, A. M., Barak, B., et al. (2023). *Scaling Data-Constrained Language Models.* NeurIPS 2023. arXiv:2305.16264. (abstract: "training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data")
27. Prashanth, U. S., Deng, A., O'Brien, K., et al. (2025). *Recite, Reconstruct, Recollect: Memorization in LMs as a Multifaceted Phenomenon.* ICLR 2025. arXiv:2406.17746.
28. Rasul, K., Ashok, A., Williams, A. R., et al. (2023). *Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting.* arXiv:2310.08278.
29. Shi, J., Ma, Q., Ma, H., Li, L. (2024). *Scaling Law for Time Series Forecasting.* NeurIPS 2024. arXiv:2405.15124.
30. Shilov, I., Meeus, M., de Montjoye, Y.-A. (2024/2025). *The Mosaic Memory of Large Language Models.* Nature Communications (per Semantic Scholar; not checked on the journal site). arXiv:2405.15523.
31. Ansari, A. F., et al. (2025). *Chronos-2: From Univariate to Universal Forecasting.* arXiv:2510.15821. (Author list not checked.)
32. Shi, X., Wang, S., Nie, Y., et al. (2025). *Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts.* ICLR 2025. arXiv:2409.16040.
33. Tirumala, K., Markosyan, A. H., Zettlemoyer, L., Aghajanyan, A. (2022). *Memorization Without Overfitting: Analyzing the Training Dynamics of Large Language Models.* NeurIPS 2022. arXiv:2205.10770.
34. Datadog (Cohen, B., et al.) (2025). *This Time is Different: An Observability Perspective on Time Series Foundation Models* (Toto). arXiv:2505.14766. (Author list not checked.)
35. Xie, R., Wang, J., Huang, R., Zhang, M., Ge, R., Pei, J., Gong, N. Z., Dhingra, B. (2024). *ReCaLL: Membership Inference via Relative Conditional Log-Likelihoods.* arXiv:2406.15968 (v2). Local PDF, Table 2. The PDF header gives no venue; EMNLP 2024 is UNVERIFIED.
36. Wei, J. T.-Z., Wang, R. Y., Jia, R. (2024). *Proving membership in LLM pretraining data via data watermarks.* ACL 2024 (Findings: UNVERIFIED). arXiv:2402.10892.
37. Woo, G., Liu, C., Kumar, A., Xiong, C., Savarese, S., Sahoo, D. (2024). *Unified Training of Universal Time Series Forecasting Transformers* (Moirai). ICML 2024. arXiv:2402.02592.
38. Yang, R., Sehgal, J., Bayati, K. (2026). *How much does pretraining contamination help time series foundation models?* arXiv:2611.35071. Code: github.com/Runshi-Yang/tsfm-contamination.
39. Yao, Q., Yang, C.-H. H., Jiang, R., Liang, Y., Jin, M., Pan, S. (2025). *Towards Neural Scaling Laws for Time Series Foundation Models.* ICLR 2025. arXiv:2410.12360.
40. Yu, D., Zhang, H., Chen, W., Yin, J., Liu, T.-Y. (2021). *How Does Data Augmentation Affect Privacy in Machine Learning?* AAAI 2021. arXiv:2007.10567 (later retitled).
41. Zarzecki, W., Dubiński, J., Cygert, S. (2026). *The Reliability Gap in Benchmark Auditing: Distribution Shift and Scale as Failure Modes of Contamination Detection.* arXiv:2606.03305.
42. Zawalski, M., et al. (2025). *Detecting Data Contamination in LLMs via In-Context Learning* (CoDeC). arXiv:2510.27055. Local PDF.
43. Zhang, C., Ippolito, D., Lee, K., Jagielski, M., Tramèr, F., Carlini, N. (2023). *Counterfactual Memorization in Neural Language Models.* NeurIPS 2023. arXiv:2112.12938.
44. *Uncovering the Tells: Efficient Black-Box Audits for LLM Data Contamination* (2026). Seen only through S2 citation contexts; authors and arXiv id UNVERIFIED.
45. Rossi, L., Aerni, M., Zhang, J., Tramèr, F. (2025). *Membership Inference Attacks on Sequence Models.* DLSP 2025 workshop. arXiv:2506.05126. (abstract only; marginal)
46. Taleb, F., Gazeau, I., Laurent, M. (2025). *A new membership inference attack that spots memorization in generative and predictive models: LBRM.* arXiv:2505.03490. (abstract only; TS imputation, marginal)

**Not covered or not found:** a dedicated "Rezaei" augmentation-aware MIA paper (not looked up, UNVERIFIED); Moirai-MoE and TimesFM-2.x training details (not fetched); Feldman 2020 STOC "long tail" paper (not opened).
