# scite re-check of the references and of how later work cites the central papers

Date: 2026-12-03. Tool: scite MCP (`verify_papers`, `get_citation_statements`, `search_literature`, `read_fulltext`).
Scope: the 47 entries under "Key references" (the brief said about 49) in `docs/literature-review.html`, plus citation statements for 18 central papers.

How to read this:
- **verified** = scite matched the DOI to a record and the title/year agree with the page. **could_not_verify** = scite has no record. It does *not* mean the paper is fake.
- scite indexes arXiv preprints and venue versions as **separate records**, with separate counts. "n stmts / m pubs" = citation statements / citing publications in scite.
- scite labels most statements in this field "mentioning". Contrasting statements are rare (see §2). Text marked *contentDenied* was withheld because of the license. Only verbatim scite snippets are quoted below.

---

## 1. Reference table (47 entries)

Result: **44 verified, 3 could_not_verify** (45 arXiv DOIs + 2 reference strings) (TimeCanary, Goerg 2013 as an ICML string, Kaya & Dumitras 2021). No retractions, editorial notices or predatory-journal flags. scite flagged `contrastingEvidence` for 2 references (Carlini 2023, Shokri 2017). Neither one bears on the review (see §2).

| # | Page entry | DOI checked | Status | Issue / note |
|---|---|---|---|---|
| 1 | Aksu 2024 GIFT-Eval | 10.48550/arXiv.2410.10393 | verified | – |
| 2 | Ansari 2024 Chronos, TMLR | 10.48550/arXiv.2403.07815 | verified | 319 stmts / 848 pubs |
| 3 | Ansari 2025 Chronos-2 | 10.48550/arXiv.2510.15821 | verified | 186 / 302 |
| 4 | Banaei 2026 OLMo 2 | 10.48550/arXiv.2610.41732 | verified | – |
| 5 | Biderman 2023 | 10.48550/arXiv.2304.11158 | verified | – |
| 6 | Bordt 2025 ICML | 10.48550/arXiv.2410.03249 | verified | arXiv year 2024; ICML 2025 is fine |
| 7 | Carlini 2021 USENIX | 10.48550/arXiv.2012.07805 | verified | arXiv year 2020; venue 2021 is fine |
| 8 | Carlini 2022 LiRA S&P | 10.48550/arXiv.2112.03570 | verified | arXiv 2021 |
| 9 | Carlini 2023 ICLR | 10.48550/arXiv.2202.07646 | verified | 2 contrasting stmts (§2). Not relevant to the review |
| 10 | Cohen 2025 Toto/BOOM | 10.48550/arXiv.2505.14766 | verified | Title in scite: "This Time is Different: An Observability Perspective on Time Series Foundation Models". The page's "Toto / BOOM" is a nickname, not the title. Consider giving the full title |
| 11 | Das, Zhang, Tramèr 2024 Blind Baselines | 10.48550/arXiv.2406.16201 | verified | **A venue version exists: IEEE SPW 2025, 10.1109/spw67851.2025.00016** (12 stmts / 48 pubs). The page gives only the arXiv version |
| 12 | Duan 2024 COLM | 10.48550/arXiv.2402.07841 | verified | 34 / 194. No venue DOI in scite |
| 13 | Faw, Sen, Zhou, Das 2025 ICML | 10.48550/arXiv.2410.24087 | verified | Author order matches scite (Faw first) |
| 14 | Feng 2025 Kairos | 10.48550/arXiv.2509.25826 | verified | scite's author list starts "Shaocheng Lan", but its OpenURL record has aulast=Feng. Notes give Feng, Lan, …. Probably fine; check the arXiv page once |
| 15 | Fore 2026 Pooling Helps | 10.48550/arXiv.2610.01831 | verified | – |
| 16 | Goerg 2013 ForeCA, ICML | string; title search | could_not_verify (string) | scite has the preprint **"Forecastable Component Analysis (ForeCA)", G. M. Goerg, arXiv 1205.4591 (2012)**. The ICML 2013 (PMLR) version is not indexed. You could add the arXiv id |
| 17 | Han 2026 TimeCanary | 10.48550/arXiv.2612.00890 | **could_not_verify** | "Registered at doi.org, but Scite has no record of it". The DOI resolves, so the paper probably exists but is too new to be indexed |
| 18 | Hayes 2025 NeurIPS | 10.48550/arXiv.2505.18773 | verified | scite title: "Exploring the limits of strong membership inference attacks on large language models". The page's short title is fine |
| 19 | He 2024 RAPID, CCS | 10.48550/arXiv.2409.00426 | verified | – |
| 20 | Johansson 2025 | 10.48550/arXiv.2509.04169 | verified | 0 citation statements in scite |
| 21 | Kandpal 2022 ICML | 10.48550/arXiv.2202.06539 | verified | – |
| 22 | Kaya & Dumitras 2021 ICML | string + keyword search | **could_not_verify** | scite only finds Kaya, Hong, Dumitraş 2020 "On the Effectiveness of Regularization Against MIAs" (10.48550/arXiv.2006.05336), which is a *different* paper. The ICML 2021 paper "When Does Data Augmentation Help With Membership Inference Attacks?" is not in scite. Check it by hand (PMLR v139) |
| 23 | Koren 2024 ACML | 10.48550/arXiv.2407.02870 | verified | 0 stmts / 3 pubs |
| 24 | Lau 2026 Uncovering the Tells | 10.48550/arXiv.2611.30639 | verified | – |
| 25 | Li, Xie 2026 TSFMAudit | 10.48550/arXiv.2605.26161 | verified | Author order Li, Xie, Shen matches |
| 26 | Lian 2025 ICML | 10.48550/arXiv.2505.20955 | verified | – |
| 27 | Maini 2024 NeurIPS | 10.48550/arXiv.2406.06443 | verified | – |
| 28 | Mattern 2023 Findings ACL | 10.48550/arXiv.2305.18462 | verified | Venue DOI **10.18653/v1/2023.findings-acl.719** (124 / 188). You could add it |
| 29 | Meeus 2024 Copyright Traps | 10.48550/arXiv.2402.09363 | verified | – |
| 30 | Meeus 2025 SoK, SaTML | 10.48550/arXiv.2406.17975 | verified | Venue DOI 10.1109/satml64287.2025.00028 shows up as a citer of Con-ReCall/ReCaLL |
| 31 | Meyer 2025 | 10.48550/arXiv.2510.13654 | verified | Full title: "Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges" |
| 32 | Shilov, Meeus, de Montjoye, Mosaic Memory | 10.48550/arXiv.2405.15523 | verified | **The page gives no year.** scite: 2024 |
| 33 | Shokri 2017 S&P | 10.48550/arXiv.1610.05820 | verified | arXiv 2016. 1 contrasting stmt (regularization; irrelevant) |
| 34 | Tirumala 2022 | 10.48550/arXiv.2205.10770 | verified | – |
| 35 | Tobaben 2025 NeurIPS | 10.48550/arXiv.2402.06674 | verified | scite title: "Impact of Dataset Properties on Membership Inference Vulnerability of Deep Transfer Learning" |
| 36 | Wang 2024 Con-ReCall | 10.48550/arXiv.2409.03363 | verified | 0 classified stmts, 14 citing papers (unclassified). No venue version in scite |
| 37 | Watson 2022 ICLR | 10.48550/arXiv.2111.08440 | verified | arXiv 2021. 75 / 75 |
| 38 | Woo 2024 Moirai | 10.48550/arXiv.2402.02592 | verified | Title "Unified Training of Universal Time Series Forecasting Transformers". Moirai was ICML 2024; the page gives no venue |
| 39 | Xie 2024 ReCaLL | 10.48550/arXiv.2406.15968 | verified | **Venue: EMNLP 2024, 10.18653/v1/2024.emnlp-main.493** (19 / 61). The page gives only arXiv |
| 40 | Yang, Sehgal, Bayati 2026 | 10.48550/arXiv.2611.35071 | verified | 0 citations yet |
| 41 | Yeom 2018 CSF | 10.48550/arXiv.1709.01604 | verified | arXiv 2017. Venue DOI **10.1109/csf.2018.00027** (1432 / 1540) |
| 42 | Zare & Shmamsinejadbabaki 2026 | 10.48550/arXiv.2610.24643 | verified | – |
| 43 | Zarzecki, Dubiński, Cygert 2026 Reliability Gap | 10.48550/arXiv.2606.03305 | verified | 0 citations; full text contentDenied |
| 44 | Zawalski 2025 CoDeC | 10.48550/arXiv.2510.27055 | verified | 4 stmts / 5 pubs |
| 45 | Zhang & Gilpin 2026 Context Parroting, ICLR | 10.48550/arXiv.2505.11349 | verified | arXiv 2025 |
| 46 | Zhang 2025 Min-K%++ ICLR | 10.48550/arXiv.2404.02936 | verified | 50 / 25 |
| 47 | Zhang & Stadie 2026 | 10.48550/arXiv.2608.02985 | verified | – |

(47 list items. Goerg and Kaya were checked as reference strings, as requested.)

---

## 2. Central papers: scite counts, contrasting and supporting statements

### Summary of counts

| Paper | scite record(s) | stmts / citing pubs | contrasting | supporting |
|---|---|---|---|---|
| CoDeC 2510.27055 | arXiv | 4 / 5 | 0 | 0 |
| ReCaLL 2406.15968 | arXiv; EMNLP 10.18653/v1/2024.emnlp-main.493 | 34 / 8; 19 / 61 | 0 | 0 |
| Con-ReCall 2409.03363 | arXiv | 0 classified, 14 citing papers listed | 0 | 0 |
| Duan 2024 2402.07841 | arXiv only | 34 / 194 | 0 | 1 |
| Watson 2022 2111.08440 | arXiv only | 75 / 75 | 0 | 1 |
| Yeom 2018 | arXiv 1709.01604; CSF 10.1109/csf.2018.00027 | 8 / 15; 1432 / 1540 | 0; **1** | 0; 24 |
| Carlini 2023 2202.07646 | arXiv | 198 / 544 | **2** | 9–10 |
| Mattern 2023 | arXiv 2305.18462; ACL 10.18653/v1/2023.findings-acl.719 | 34 / 19; 124 / 188 | 0 | 0 |
| Chronos 2403.07815 | arXiv | 319 / 848 | 0 | 2 |
| Chronos-2 2510.15821 | arXiv | 186 / 302 | 0 | 0 |
| TSFMAudit 2605.26161 | arXiv | 4 / 3 (+4 unclassified citers) | 0 | 0 |
| Yang 2026 2611.35071 | arXiv | 0 | – | – |
| TimesFM-ICF 2410.24087 | arXiv | 10 / 24 | 0 | 0 |
| Das 2024 Blind Baselines | arXiv 2406.16201; SPW 10.1109/spw67851.2025.00016 | 19 / 8; 12 / 48 | 0 | 1 (arXiv); 1 (SPW) |
| Reliability Gap 2606.03305 | arXiv | 0 | – | – |
| Min-K%++ 2404.02936 | arXiv | 50 / 25 | 0 | 0 |
| Meyer 2025 2510.13654 | arXiv | 17 / 26 (37 listed incl. unclassified) | 0 | 0 |
| Johansson 2025 2509.04169 | arXiv | 0 | – | – |

**Main result: none of the MIA / contamination papers the review relies on (CoDeC, ReCaLL, Con-ReCall, Duan, Watson, Das, Min-K%++, Mattern, TSFMAudit, Meyer) has a contrasting citation statement in scite.** The only contrasting statements are on Carlini 2023 and Yeom 2018, and both are only loosely related to the review.

### All contrasting statements found

1. **Carlini et al. 2023 (Quantifying Memorization)**, cited by *Extracting Training Dialogue Data from Large Language Model based Task Bots* (10.48550/arXiv.2603.01550), section "dialogue schema extraction results":
   > "Interestingly, we observe that as the length of the prefixes increases, precision decreases. This finding contradicts the previous study [9], which suggests that more context leads to increased precision."

   > "This trend continues until the prefixes reach a certain length (greater than 6 in our analysis), at which point the precision begins to improve again. This finding contradicts the prior study [9], which suggests that an increase in the number of context tokens enhances the ability to extract memorized text. To understand why, we explore the unique characteristics of finetuned task bots considering: 1) how dialogue data repeats in the training dataset and 2) the one-to-many nature of dialogue, where a single dialogue history can lead to multiple valid responses."

   *Bears on:* not the size claim (A2). It disputes Carlini's "more context → more extraction" result, and only for fine-tuned dialogue bots. The second excerpt names "one-to-many" continuations as the reason, which is the same mechanism as **A1** (forecasting is ambiguous: many futures fit one history). It is weak, indirect support for A1, not evidence against the review.

2. **Yeom et al. 2018 (CSF)**, cited by *Influence of Training Data on the Invertability of Neural Networks for Handwritten Digit Recognition* (10.1109/icmla52953.2021.00122), conf. 0.67:
   > "While previous work [9] suggested that inversion susceptibility increases with the magnitude of the generalization error, we showed that overfitting is at least not the only factor determining the quality of the inversion result, as the inversion result of models trained for only one epoch is more accurate than that of models trained for six epochs."

   *Bears on:* **C / A3** only loosely (model inversion, not MIA). It agrees with the review's use of Yeom as "overfitting is sufficient, not necessary". No change needed.

3. (From `verify_papers`) **Shokri 2017**, cited by 10.48550/arXiv.1802.04889: regularization does not stop their attack. Not relevant to the review.

### Most relevant supporting / mentioning statements

**Carlini 2023: memorization grows with model size (A2).** These are supporting statements, including from another modality:
- PaLM (10.48550/arXiv.2204.02311): "Larger models have a higher rate of memorization than smaller models. The slope of a log-linear fit is very close to what was previously observed in Carlini et al (2022)…"
- Code (10.1145/3597503.3639133): "Our results also confirm that the log-linear relation between size and memorisation, which has been observed by other works [11,29] holds for LLMs trained on code as well."
- **Tabular / ICL (10.48550/arXiv.2512.08875, "When Tables Leak")**: "Privacy leakage scales with model size. These results are consistent with prior evidence that memorization grows with model capacity [8,9]." This is the closest cross-modality support for A2: numeric data, and it includes TabPFN-V2.

**Yeom 2018, time-series citers:** 10.48550/arXiv.2511.05289 (clinical TS forecasting): "although the simple loss-based MIA of Yeom et al (2018) is weaker than attack scenarios based on shadow or reference models …, it is still effective for complex applications like multivariate TSF on sparsely sampled medical data." 10.48550/arXiv.2602.10631 (supporting): "Yeom et al (2018) corroborate these results, indicating that overfitting is sufficient but not necessary for privacy attacks to succeed."

**Duan 2024 (A2, A4 premise):** 10.48550/arXiv.2608.12652: "Duan et al [24] evaluate this family across Pythia models from 160M to 12B on Pile train versus Pile test and find performance barely above chance, attributing it to a very large corpus seen close to once and a member boundary made fuzzy by near-duplicates." 10.48550/arXiv.2609.10830: "A careful evaluation across model sizes and domains found that most membership tests on large language models barely beat a coin flip [Duan et al, 2024]". The only supporting statement (10.48550/arXiv.2602.01150, unlearning audits) is generic.

**Das 2024 Blind Baselines (Fix / C):** supporting, from Banaei 2026 (in the review): "They rank documents mainly by how surprising they are to the model; members and non-members in a post hoc split differ in surprisingness, matched pairs do not, and when the difficulty axis is removed, little remains. This is consistent with Das et al [12]…". This directly supports the review's **difficulty-calibration fix** and **C**.

**Watson 2022:** only one supporting statement (Kandpal 2022, already in the review). Nothing new.

**ReCaLL (EMNLP and arXiv records): what citers report**
- Window-based MIA (10.48550/arXiv.2601.02751; already in A4 notes): ReCaLL ≈ 0.51–0.59 AUC on fine-tuned LLMs, about at the level of the LOSS attack.
- MIAs on diffusion LMs (10.48550/arXiv.2601.20125; already in A4 notes): "Traditional LLM MIAs (Fu et al, 2024;Xie et al, 2024;Wang et al, 2025;Duan et al, 2023) show limited effectiveness when applied to DLMs". This is evidence for **A4**: the prefix trick depends on left-to-right likelihood.
- **SimMIA (10.48550/arXiv.2601.11314; NOT in review)**: "employing prefixes from outof-domain sources leads to performance degradation", and "We hypothesize that the variance in random selection arises from the varying semantic similarity between the prefix and the test instance (Xie et al, 2024)." This bears on the prefix-swap runs (foreign-source prefixes) and on **A4**.
- Data laundering (10.48550/arXiv.2604.01904): ReCaLL AUC 0.999 in the standard setting. This is the "text works near-perfectly" side of the premise.

**Chronos / Chronos-2:** no contrasting statements. Term filters ("memorization", "membership", "contamination", "leakage", "model size", "group attention") return no statement about MIA or memorization measured *on* Chronos. The only relevant ones:
- Privacy-preserving TS-transformer survey (10.3390/ai7090340, MDPI *AI* 2026; NOT in review): "As time-series foundation models [36,87,88,97] scale to large pre-training corpora, similar memorization risks may arise, though they have not yet been empirically demonstrated for forecasting models." and "Chronos [87] tokenizes time-series values … By mapping continuous values to discrete tokens, Chronos may be vulnerable to the same verbatim memorization attacks demonstrated for text LLMs". This is useful as a "gap" citation for the thesis. Note that the survey misses TSFMAudit and Yang 2026.
- 10.48550/arXiv.2512.07624 (supporting Chronos): "larger models with more parameters generally achieve more accurate predictions … However, model size alone does not always guarantee better performance." This is about accuracy, not memorization.

**TSFMAudit (B1 smoothing, A1):** LLM-agents forecasting survey (10.48550/arXiv.2608.23058; NOT in review): "TSFMAudit reveals that text-adapted loss detectors are unreliable for time-series models, as low forecast loss often reflects series smoothness or strong generalization rather than memorization [95]." An independent paper reads TSFMAudit the same way the review does, which supports **B1/A1**.

**Meyer 2025:** all mentioning. Notable: QuitoBench (10.48550/arXiv.2603.26017): "Meyer et al (2025) identify two leakage channels: direct overlap from multi-purpose reuse of public datasets across training and evaluation pipelines, and indirect leakage from temporally correlated series sharing common causal drivers."

**Min-K%++, Mattern, TimesFM-ICF, Chronos-2:** nothing relevant beyond "mentioning".

---

## 3. All citing papers for the 8 listed papers, and flagged new ones

| Cited paper | Citing papers in scite |
|---|---|
| CoDeC | Structural CoT (10.48550/arXiv.2610.15107, in A4 notes); Shijing translation (10.18653/v1/2026.findings-acl.542, in B1 notes); Anchored or Drifting (10.48550/arXiv.2606.31991, **new**); Zhang & Stadie 2026 (10.48550/arXiv.2608.02985, in review); Memorization Diagnostics for Code LLMs Should be Scale-Aware (10.48550/arXiv.2608.12771, **new**) |
| ReCaLL | arXiv: 34 stmts from ~12 papers; EMNLP: 19 stmts plus 11 unclassified citers. All LLM / reasoning / diffusion-LM / MoE. **No time-series citer** (term "time series" = 0) |
| Con-ReCall | 14 unclassified: SoK (in review), Window-based & Diffusion-LM MIA (in notes), Evidentiary Limits (in notes); **new:** Scaling Up MI (Puerto, NAACL Findings 2025), SimMIA / MI in the Wild, ICP-MIA (NDSS 2026), MI in knowledge distillation, targeted extraction (SaTML 2026), SOFT, reverse-engineering survey, AnalogFed, CVSS validity, contrastive-decoding diffing. None is about time series |
| TSFMAudit | LLM-agents forecasting survey (2608.23058, new); A Later Test Set Is Not a New Domain (2609.10357, **new**); Evaluation Choices Decide the Forecasting Leaderboard (2609.27867); unclassified: TSFMs for energy (10.1016/j.egyai.2026.100959), realised-variance release-date control (10.1016/j.finr.2026.100199), IND-Eval (2610.16652), Severe but Harmless (2611.21562). All time series; none in the review |
| Yang 2026 | none yet |
| Chronos-2 | 302 citing pubs (186 stmts). Screened with term filters (leakage, contamination, membership, memorization, privacy, group attention) instead of paging through all of them. Contamination-related: Electricity price TSFMs (2607.02623, already in A4 notes); carbon prices, leakage-free (10.3390/en19204999, new, applied); MACROCAST (2606.28670, synthetic pretraining, "no temporal contamination") |
| Meyer 2025 | 37 entries (17 classified). TS-evaluation papers: QuitoBench, MACROCAST, Look-Ahead Bias (2609.20554 / SSRN 10.2139/ssrn.7486919), A Later Test Set (2609.10357), TS-Arena, Impermanent, Tracing the Evidence (10.1145/3806096.3844831), Controversies in zero-shot (10.70267/cai.v3n6.0120), etc. None is in the review |
| Johansson 2025 | none in scite |

### Flagged citing papers (relevance to the thesis)

| Paper | DOI | Flag | Note |
|---|---|---|---|
| **Memorization Diagnostics for Code LLMs Should be Scale-Aware** (Rajput et al. 2026) | 10.48550/arXiv.2608.12771 | (b)? (c) | Cites CoDeC, but scite has **no abstract or full text** (contentDenied, `read_fulltext` returns empty), so what it says about CoDeC and scale **could not be checked**. The title suggests size-dependence of memorization diagnostics (A2). Read the arXiv PDF by hand |
| **Anchored or Drifting** (Łapacz, Pawlak 2026) | 10.48550/arXiv.2606.31991 | (b) cross-modality, (c) | MADreMIA: iterative self-generation for MIA/DI across image AR, diffusion, LMs, audio. Abstract: one-shot signals give "limited sensitivity across modalities". No full text, so its CoDeC passage could not be read. Moderate relevance to A4 (multi-modality) |
| **CheckMIABench** (Wang et al. 2026) | 10.48550/arXiv.2606.17464 | (b) size, (c) | Cites ReCaLL and benchmarks it on Pythia 70M–2.8B and OLMo 7B with same-distribution members/non-members (training-order split). Full text: "None of the attacks proposed achieve AUCs that are statistically significantly above the blind baseline of 0.5 across any model size from 70m to 2.8b." and "MoPe … 2.5x above the random baseline … on the 70m model, this performance diminishes on larger models." **Important for A4's premise and for A2** (see §4) |
| **Detectable Only Where It Is Confounded** (2026) | 10.48550/arXiv.2609.10830 | (b) size, (c) | Uses exact duplication counts on OLMo-2/Pythia, 1B–13B. Abstract: "five models from 1B to 13B parameters carry at most a faint trace of their own exposure" (rank corr ≈ −0.08); a signal appears only above ~1,000 copies; "Above a thousand copies the gap grows with model size"; register-shifted controls move AUC "from 0.83 to 0.94". Bears on **A3** (repetition), **A2**, **C** |
| **A Later Test Set Is Not a New Domain** (Moghadasi et al. 2026) | 10.48550/arXiv.2609.10357 | (a), (c) | TSFMs on post-release hold-outs. Abstract: "seasonal strength and spectral entropy … do not account for the pattern"; the gains track "corpus familiarity" (TimesFM on Wikipedia pageviews); "a temporal hold-out removes memorisation of a window but not familiarity with a domain." Bears on **B1** (smoothness does not explain the advantage) and on what a dataset-level score like CoDeC detects (domain familiarity vs membership) |
| **Scaling Up Membership Inference** (Puerto et al., Findings NAACL 2025) | 10.18653/v1/2025.findings-naacl.234 (arXiv 10.48550/arXiv.2411.00154) | (b), (c) | Cites Con-ReCall. MIA succeeds when aggregated over many documents (dataset/collection level), which is relevant to dataset-level CoDeC and to A2. **No text in scite**, so it is not quoted. Read by hand |
| **SimMIA / MI on LLMs in the Wild** (Yi, Li 2026) | 10.48550/arXiv.2601.11314 | (c) | Out-of-domain prefixes hurt a ReCaLL-style score (quoted in §2). Relevant to the prefix-swap design |
| **Excess Separability** (2026) | 10.48550/arXiv.2608.12652 | (c) | Nuisance-controlled contamination probing; restates Duan (Pythia 160M–12B near chance) and Das. Supports the Fix / C framing |
| **Privacy-Preserving Transformers for TS Forecasting: survey** (Kantheti et al., *AI* 2026) | 10.3390/ai7090340 | (a), (c) | States that TSFM memorization is "not yet empirically demonstrated". Useful as a gap statement |
| **LLM-based Agents for Forecasting** survey (2026) | 10.48550/arXiv.2608.23058 | (a), (c) | Independent summary of TSFMAudit: low loss reflects "series smoothness or strong generalization rather than memorization" (B1) |
| **Embedding-Space Data Augmentation vs MIA in Clinical TS Forecasting** (Fracarolli et al. 2025) | 10.48550/arXiv.2511.05289 | (a), (c) | Loss MIA is "still effective" on multivariate clinical TSF. A time-series MIA paper the review lacks; also relevant to Kaya & Dumitras (augmentation) |
| **Generative clinical TS models … are privacy preserving** (2026) | 10.48550/arXiv.2602.10631 | (a), (c) | TS generative models with moderate data resist MIAs. Minor |
| **When Tables Leak** (Ward et al. 2025) | 10.48550/arXiv.2512.08875 | (b) cross-modality, (c) | Numeric-digit memorization in LLM/TabPFN tabular generation; "Privacy leakage scales with model size". Cross-modal support for A2 |
| Does Training on Future Data Pay? (Chen et al. 2026) | 10.48550/arXiv.2609.20554 | (a), (c) | Look-ahead exposure in financial TSFMs did *not* raise accuracy ("Temporal exposure therefore establishes an information-set violation, not sufficient evidence of inflated predictive accuracy"). Matches Yang 2026's "contamination helps little" message |
| Structural CoT (2026) | 10.48550/arXiv.2610.15107 | already in A4 notes | Uses CoDeC with a Pythia-1.4B uncontaminated reference model (the reference-comparison recommendation). Supports the "Fix" with a reference model |

Not flagged (off-topic citers: applied forecasting, RL/RLVR MIAs, MoE routing, watermarking, etc.): listed in the counts above, excluded.

---

## 4. Conclusions

### Corrections the review page needs
1. **ReCaLL**: add the venue "EMNLP 2024" (10.18653/v1/2024.emnlp-main.493).
2. **Das, Zhang, Tramèr**: published at **IEEE SPW 2025** (10.1109/spw67851.2025.00016). Add the venue/year.
3. **Shilov, Meeus, de Montjoye, Mosaic Memory**: the year is missing (arXiv 2024).
4. **Kaya & Dumitras 2021**: could not be verified in scite. Confirm against PMLR v139 and do not confuse it with Kaya, Hong, Dumitraş 2020 (arXiv 2006.05336).
5. **Goerg 2013**: optionally add arXiv 1205.4591 so the entry can be checked.
6. **TimeCanary 2612.00890**: DOI registered but not indexed in scite. Keep it, but mark it as "preprint, not independently indexed yet".
7. Optional: give full titles for Cohen 2025 ("This Time is Different…") and Meyer 2025 ("Rethinking Evaluation in the Era of TSFMs…"); add Mattern's ACL DOI, Yeom's CSF DOI and Moirai's venue (ICML 2024).
No title, year or author-order mismatches otherwise. (Kairos: scite's author list is ambiguous; the notes have Feng first, which matches scite's OpenURL record.)

### New evidence for / against the verdicts
- **Against the premise "text MIAs work near-perfectly" (A4 framing):** CheckMIABench finds ReCaLL and the others not significantly above 0.5 at every Pythia size from 70M to 2.8B under a clean same-distribution split. *Detectable Only Where It Is Confounded* finds an exposure trace only above ~1,000 copies. Together with Duan/Das these suggest the TS-vs-text gap may be partly an artifact of text benchmarks. The thesis should state *which* text set-up (CoDeC's dataset level, contaminated benchmarks) is "near-perfect". Neither paper tests CoDeC itself.
- **For A2 (size), with nuance:** Carlini-style "memorization grows with size" has many supporting statements (PaLM, code, tabular/TabPFN). But CheckMIABench says MoPe's advantage "diminishes on larger models", and *Detectable Only…* sees growth with size only above 1,000 copies. So size helps only together with repetition (A3).
- **For A3 (repetition):** *Detectable Only…* (threshold ~1,000 copies) and PaLM ("Examples that are only seen once are much less likely to be memorized").
- **For B1 / A1:** independent restatement of TSFMAudit ("low forecast loss often reflects series smoothness"); the Carlini-contrasting dialogue paper names "one-to-many" continuations as what weakens extraction.
- **Nuance for B1:** *A Later Test Set…* finds that seasonal strength and spectral entropy do *not* explain where TSFMs win; domain familiarity does. A dataset-level CoDeC score may measure domain familiarity, not membership. This is worth a sentence under A1/C.
- **For the Fix (difficulty calibration with references):** Banaei 2026 → Das ("when the difficulty axis is removed, little remains"); Structural CoT uses CoDeC with a Pythia reference.
- **Still open:** what *Memorization Diagnostics for Code LLMs Should be Scale-Aware* and *Anchored or Drifting* say about CoDeC. scite has no text for either, so check them by hand.
