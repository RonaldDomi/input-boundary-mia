# Does one architecture say anything about the modality? Our own cross-architecture evidence

Written 7 Dec 2026 from the repo's result pages and `outputs/` reports (no new runs, no edits). Question (Ronald): text MIA
results transfer between LLMs because the architectures are close; TSFMs differ far more, so does focusing on one
model (Chronos-T5, or Chronos-2) say anything about *time series vs text*?

Sources read: `docs/knowledge-base.html` (ch. 1 and 3), `docs/q-findings.html`, `docs/per-model-tests.html`,
`docs/other-models-plan.html`, `docs/t5-findings.html`, `docs/nh2-results.html`, `docs/pm1-results.html`,
`docs/recall-vs-codec.html`, `docs/prefix-jobs-recap.html`, `docs/tsfmaudit-comparison.html`, `docs/ts-landscape.html`,
`docs/ts-mechanisms.html`, `docs/literature-review.html`, `docs/literature-review-2.html`, `docs/figures.html`,
`figures/5_all_models_fig3/fig3_ts.png`, `outputs/{tw6_analysis,pm1_analysis,nh1_analysis,nh2_analysis,alone_analysis,
prefix_analysis,swap_analysis,twins_check}/*.txt`, the `config.json` of `outputs/tw1_tirex, tw3_moirai*, tw4_toto,
tw5_tirex2, tw6_newdata*, ts_q2_timesfm, pm1_*`.

## 0. Two set-ups, and which models have which

Everything we have falls into two set-ups. This matters more than any architecture fact below.

| | Set-up A: "prefix + own history" | Set-up B: "CoDeC as on text" (no own history) |
|---|---|---|
| input | `[prefix 384][own history 128] -> 64 future values` | `[context piece][target 64 values]`, target scored value by value with teacher forcing, first value left out, context and target scaled independently ("S5") |
| score | Chronos-T5: mean log-prob of the future; quantile models: scaled mean quantile loss (≈ CRPS) | mean log-prob (needs a per-value likelihood) |
| statistic | share of targets hurt by the prefix (Δ < 0); dataset-level AUC seen vs unseen | same |
| runs | E2–E6 (T5 sizes), Q1–Q4 (Chronos-2, -Synth, -small, TimesFM-2.5), TW1–TW6 (TiRex 1.0/1.1, TiRex-2 ×3, Moirai 1.0/1.1 ×3, Toto 2.0 base/FT, Bolt, TimesFM-2.0), PM1 (9 models, seeds 3–4, IAAFT surrogates), TA1/TA2 (TSFMAudit pool) | NH1 (S1–S5 scaling sweep), NH2 (T5 mini/small/base/large), E4 re-scored, target-alone (loss, Min-K%, zlib, noisy neighbours), prefix map (ReCaLL/Con-ReCall, jobs 1282–1285), prefix swap (jobs 1286–1289) |
| architectures covered | 7 families, ~18 checkpoints | **Chronos-T5 only** (it is the only model that scores a target cold, value by value) |

`docs/other-models-plan.html` (19 Nov) says it plainly: "Earlier pilots on these models (tw1–tw6, pm1) all put 128
values of the target's own past in front, so none of them counts under the current rule." The planned set-up-B pilot on
Chronos-2 / Chronos-2-Synth (design A: split 32/32, design B: one value in front) has not been run.

So: the cross-architecture evidence is all set-up A; the "faithful CoDeC" evidence (NH2, swap, ReCaLL nulls) is all one
model. Ronald's worry is exactly right for set-up B and largely answered for set-up A.

## 1. Table: our cross-architecture evidence

Architecture facts from the knowledge-base cards (Ansari 2024/2025, Das 2024, Woo 2024, Auer 2025, Podest 2026, Cohen
2025) and `docs/ts-landscape.html`. AUC = dataset-level, seen vs unseen, documented labels unless noted. "n" = seen/unseen
datasets. Where two pages give different numbers for the same model, both are shown with their source; they come from
different label sets, dataset lists (31 / 34 / 36–43 / 48) or scaling conditions.

| Model | Architecture facts (tokenisation · backbone · objective · output · normalisation · context mechanism · data) | Set-up | Score | AUC and key numbers | Source |
|---|---|---|---|---|---|
| **Chronos-T5** tiny 8M … large 710M | one value = one of 4096 bins · T5 encoder–decoder · cross-entropy over bins · categorical (exact likelihood) · mean-abs scaling of the whole context · context glued into the encoder, no separator (a gap changes nothing, an end token in the middle hurts) · 28 datasets + TSMixup + KernelSynth | A | log-prob | share: tiny 0.82, mini 0.85, small 0.85, base 0.87, large 0.89 (17/14, 2 seeds); loss 0.54 at every size; Min-K%++ 0.64–0.65; noise prefix 0.66→0.86, other-dataset prefix 0.66→0.89; same-vs-noise relative AUC ≈ 0.5; E4 (small, randomised fine-tune, 16k steps) DiD +0.20, p 0.001; E3 trained vs held-out windows: nothing; E6 target perturbation 0.46–0.55; attention seen = unseen; PM1 (large, 20/17, seeds 3–4): share 0.79, ReCaLL-TS 0.75, Con-ReCall 0.53, loss 0.55, Min-K 0.63; IAAFT surrogate test 0.86 | `docs/t5-findings.html`; `outputs/pm1_analysis/report.txt` |
| Chronos-T5 mini/small/base/large | same | **B** | log-prob | share: mini 0.73, small 0.76, base 0.79, large 0.82 (20/23, p ≤ 0.005); loss baseline 0.47–0.50; help term (unseen helped more) 0.62–0.70, exploratory; NH1 (small, 16/20): share AUC 0.50 / 0.51 / 0.53 / 0.55 for scalings S1–S4 and 0.68 for S5 (large: 0.50–0.62 for S1–S4); E4 re-scored without history: +0.13, p 0.10 (n.s.; doses: grows with dose, n.s. after Holm); target alone (large): loss 0.50, Min-K% 0.53, Min-K%++ 0.59, zlib 0.52, noisy neighbours 0.49–0.67; prefix swap (member vs 2026 non-member prefix, source fixed): 0.48–0.51 at every size; faithful ReCaLL 0.47–0.49; Con-ReCall 0.47–0.56 | `outputs/nh2_analysis/report_main*.txt`; `outputs/nh1_analysis/report*.txt`; `outputs/alone_analysis/report_large.txt`; `outputs/swap_analysis/report_large.txt`; `docs/prefix-jobs-recap.html` |
| **Chronos-Bolt** base 205M | patches of 16 · T5 encoder–decoder · quantile loss · 9 quantiles, direct multi-step · (scaling as Chronos; card) · glued context · corpus "~100B observations", list not published | A | quantile loss | share 0.78 (Chronos label list, 10-model figure; "9 of 10 models judged with nearly the same label list"), loss 0.68, Min-K 0.66; on the 34-dataset benchmark with matched prefix: 0.74 [0.55, 0.90], p 0.011; on TSFMAudit's 137-dataset pool (name-matched labels): 0.58 / 0.57 unit-level, i.e. nothing | `figures/5_all_models_fig3/fig3_ts.png`; `docs/tsfmaudit-comparison.html` |
| **Chronos-2** 120M (+ small 28M) | patches of 16 · encoder-only, T5-style · quantile loss · 21 quantiles · per-series mean/std + arcsinh (a group member does not rescale the target) · time attention + **group attention** across series, REG separator token · real data + synthetic "multivariatizers"; labels 16–20 seen / 15–17 unseen ("select datasets" caveat) | A | quantile loss | pre-registered prefix, shared scale: **0.75 [0.58, 0.90]**, p 0.006 (Holm 0.024); matched 0.80; noise prefix 0.70; group rows same K=2 0.77, K=32 0.81, other-dataset rows K=8 0.81; loss 0.60 [0.40, 0.79]; Min-K 0.59; jitter of own history 0.51; help term (same − other rows) **0.50** in every form; attention same for seen/unseen; Q3 randomised fine-tune DiD +0.12, p 0.0023 (Holm 0.012), group-rows score +0.16; series-level within fine-tuned datasets: group rows 0.57–0.61, loss 0.53–0.55; small: 0.67 (matched 0.74), loss 0.59; TW6 (16/15 and 20/17): 0.80 / 0.82, loss 0.60 / 0.64; PM1 (19/17): share 0.79, ReCaLL 0.80, Con-ReCall 0.62, classical 0.57, loss 0.59, Min-K 0.60; surrogate test 0.73 | `docs/q-findings.html`; `outputs/tw6_analysis/tests.txt`; `outputs/pm1_analysis/report.txt` |
| **Chronos-2-Synth** (twin: same recipe, synthetic data only) | as Chronos-2 | A | quantile loss | on Chronos-2's labels: prefix 0.43, matched 0.44, noise 0.43, group rows 0.34–0.42, loss 0.58, jitter 0.49; **matched noise 0.76** (reads dataset properties; dropped); figure: 0.42; Chronos-2 − Synth difference: AUC 0.77–0.80, p 0.0005 (20/17); fresh new sources: Synth 0.47–0.62 vs Chronos-2 0.78–0.86 | `docs/q-findings.html`; `outputs/tw6_analysis/tests.txt` |
| **TimesFM-2.5** 200M | patches of 32 · decoder-only ("patched decoder") · MSE / point head + continuous quantile head · scale from the start of the context (TimesFM 1: first input patch; 2.5 allows only native or matched) · glued context, no separator (TimesFM-ICF adds one but is a different checkpoint) · GiftEvalPretrain, Wiki pageviews ≤ Nov 2023, Trends ≤ 2022; labels 11–14 seen / 18–22 unseen, "weaker labels" | A | quantile loss | prefix **0.77 [0.56, 0.93]**, p 0.006 (own labels, 11/18); matched 0.71; noise 0.75; other dataset 0.74; loss 0.53 [0.31, 0.73]; jitter 0.63; TW6: 0.70 (11/18) / 0.63 (14/22), loss 0.54 / 0.52; PM1 (13/22): share 0.69, ReCaLL 0.58, Con-ReCall 0.34, classical ratio 0.76, loss 0.52, Min-K 0.51; surrogate test 0.70; crossover vs Chronos-2 on 15 discordant datasets +0.30, p 0.044 (Holm 0.13); false alarms on fresh sources: share 0/3 (the only model without them) | `docs/q-findings.html`; `outputs/tw6_analysis/tests.txt`; `outputs/pm1_analysis/report.txt` |
| TimesFM-2.0 500M | as 2.5, context 2048; labels 8–10 seen / 20–23 unseen | A | quantile loss | share 0.61 / 0.60; **loss 0.86 / 0.79**, Min-K 0.86 / 0.80 (loss works here); PM1 (9/23): share 0.62, ReCaLL 0.80, Con-ReCall 0.82, loss 0.80, Min-K 0.82; on TSFMAudit's pool: 0.45 / 0.46 | `outputs/tw6_analysis/tests.txt`; `outputs/pm1_analysis/report.txt`; `docs/tsfmaudit-comparison.html` |
| **TiRex 1.0** 35M (+ 1.1-gifteval twin) | patches of 32 · **xLSTM, recurrent** · quantile loss · 9 quantiles · z-score instance norm · glued context · Chronos datasets (TSMixup), parts of GIFT-Eval pretrain, synthetic | A | quantile loss | TW6: 0.72 (17/13) / 0.76 (23/14), loss 0.68 / 0.70, Min-K 0.67 / 0.69; PM1 (22/14): share 0.76, ReCaLL 0.77, Con-ReCall 0.43, classical 0.70, loss 0.68, Min-K 0.68, synthetic prefix 0.76; surrogate test 0.71; figure (Chronos labels): 0.69, loss 0.67; 1.0 − 1.1 twin on the 8 datasets only 1.0 trained on: share +0.07 (AUC 0.76), ReCaLL 0.82, classical 0.83, loss 0.62; on fresh sources the twins cancel (|D| ≤ 0.06); on TSFMAudit's pool: 0.56 / 0.50; 34-dataset benchmark matched: 0.69 [0.50, 0.87], p 0.032 | `outputs/tw6_analysis/tests.txt`; `outputs/pm1_analysis/report.txt`; `docs/tsfmaudit-comparison.html` |
| TiRex-2 (-gifteval-zs / -gifteval-pretrain / -fevbench) 38–44M | xLSTM + asymmetric group-attention "variate mixer" · quantile · leak-free checkpoint per benchmark | A | quantile loss | -fevbench checkpoint: share 0.58 (28/6), loss 0.50–0.51; -gp − -zs twin on fresh data: −0.06 … +0.05 (no seen/unseen AUC computed for the pair in `tests.txt`; labels inferred, 13 vs 19 flips per the plan page) | `outputs/tw6_analysis/tests.txt`; `docs/other-models-plan.html` |
| **Moirai 1.0 / 1.1** small 14M, base 91M, large 311M | multi-size patches · **masked encoder** (predicts all masked patches in one pass) · NLL of a mixture (Student-t, neg. binomial, log-normal, normal) → exact likelihood · z-score instance norm · any-variate attention with variate IDs · LOTSA (27B obs.); labels 24–27 seen / 6–10 unseen (LOTSA is huge, few clean non-members) | A | log-prob and quantile loss | share **0.45–0.51** (all three sizes, both label sets); loss 0.60–0.62; Min-K 0.61–0.65; PM1 (1.0-base, 26/10): share 0.44, ReCaLL 0.55, Con-ReCall 0.36, classical 0.40, loss 0.61, Min-K 0.62, NLL-based ReCaLL 0.36; surrogate test 0.25; fresh new sources score 0.83–0.97 (highest of all models); "came out inverted" in the pilots; TSFMAudit's own Moirai1 probe "never calls Moirai1" | `outputs/tw6_analysis/tests.txt`; `outputs/pm1_analysis/report.txt`; `docs/other-models-plan.html` |
| **Toto 2.0** 2.5B base / FT | patches · decoder-only, factorised time/variate attention · quantile (Toto 1.0 had a Student-T mixture likelihood) · private Datadog telemetry + synthetic; base saw no public forecasting data (0/41 seen); FT = base + 10k steps on public data (33/0) | A | quantile loss | base: no seen datasets, so no AUC; FT − base on datasets FT trained on vs 3 fresh controls: share D treated +0.02, control +0.09, AUC 0.16, exact p 0.98 (fails); loss D 0.60–0.62; base median share on fresh new sources 0.73 vs FT 0.85; base behaves like Synth on the surrogate test (no seen-like drop) | `outputs/tw6_analysis/tests.txt`; `docs/pm1-results.html` |

Things that are unclear or easy to misread:

- The 10-model figure (`fig3_ts.png`) uses Chronos's label list for 9 of 10 models; `figures.html` marks it "superseded
  by tab 6, which uses each model's own labels". Use TW6 / PM1 numbers, not the figure, for non-Chronos models.
- Chronos-2's 0.75 (Q1 primary, shared scaling, 16/15) vs 0.80–0.82 (TW6, matched scaling, 16/15 and 20/17) vs 0.79
  (PM1, matched, 19/17, seeds 3–4): three dataset lists and two scalings; "0.75" is the only pre-registered one.
- TimesFM-2.5's labels are weak (name match in GiftEvalPretrain); the sensitivity set holds (0.76 / 0.78) but the CI is
  ±0.15–0.19.
- "Loss at chance" is not true everywhere: TiRex loss 0.68–0.70, TimesFM-2.0 loss 0.79–0.86, Moirai 0.60–0.62. It is at
  chance on Chronos-T5 (0.47–0.55), Chronos-2 (0.59–0.64) and TimesFM-2.5 (0.52–0.54).
- On TSFMAudit's 137-dataset pool (name-matched labels, relatives of seen data labelled "unseen") our score is at chance
  for Bolt, TiRex and TimesFM-2.0 (0.45–0.58). The pre-registered primary test there is a negative result. The result
  therefore also depends on the benchmark's definition of "unseen", not only on the model.

## 2. The case FOR the worry: one architecture says little

### 2.1 Findings that are, as of today, Chronos-T5-specific

1. **Everything in set-up B.** The faithful-CoDeC numbers (NH2 0.73–0.82), the finding that the separation appears
   only under independent scaling (S5 0.68 vs S1–S4 ≈ 0.5 in NH1), the prefix-swap null (prefix membership carries
   nothing), the faithful-ReCaLL null, the Con-ReCall placebo, the n.s. E4 without history, the target-alone
   baselines (Min-K%++, zlib, noisy neighbours): all Chronos-T5. No forecaster has been run without its own history.
   The existence of the signal in set-up B hinging on one of five scaling conventions is itself an architecture fact:
   S1–S5 are five ways of handling Chronos's mean-abs scaling and bin tokeniser. A patch model has no S1–S5.
2. **The scaling/bookkeeping term.** Literature-review-2's condition 4 ("token prob = density × bin width, width =
   0.0073 × scale, so Δ shifts by log(s_with / s_without) per value") is a statement about Chronos's tokeniser. Quantile
   models have a different bookkeeping problem: "native" scaling makes mean Δ explode (−6 to −33 on Chronos-2, −2 to
   −21 on TimesFM) and only the share score survives. The fix differs per model (S5 for T5, matched for quantile
   models, native-or-matched only for TimesFM). The *existence* of a bookkeeping problem is modality; its size and the
   cure are architecture.
3. **The sharpness mechanism (E5).** "Exposure sharpens the categorical over bins (entropy 3.07 → 2.92); a prefix shifts
   predictions by a similar amount everywhere; a sharper prediction loses more" is measured on a 4096-way categorical.
   On quantile models the analogue (interval width before/after fine-tuning) is stored but not analysed. On Moirai
   (mixture density) nothing was measured.
4. **Copying / parroting.** E5's "a copy of the answer in front: +1.85 nats per step" and the KL/copy correlations are
   Chronos-T5. Zhang & Gilpin report that Chronos (CE over bins) parrots most while MSE- and quantile-trained models
   regress to the mean (`docs/ts-mechanisms.html`). So the "misled by look-alike context" story may not hold on Bolt,
   TiRex, TimesFM.
5. **The size trend.** AUC rises with size in Chronos-T5 (0.82 → 0.89 with history, 0.73 → 0.82 without). Chronos-2
   small → base agrees (0.67 → 0.75). Moirai small/base/large are all 0.45–0.51 (no trend because no signal). Two
   families, one of them a single step. Text shows the opposite (CoDeC App. A; Zarzecki 2026), and the literature
   review already flags that this needs an explanation we do not have.
6. **The first-value skip** (the jump from context into target) and the "end token in the middle" behaviour are
   T5-tokeniser facts, the analogue of CoDeC's 10-token skip. Patch models with a REG/separator token (Chronos-2,
   TimesFM-ICF) do not have this.
7. **E3 (trained part vs held-out end: no difference)** is Chronos-T5 under its natural training. On Chronos-2 after
   fine-tuning there is a weak series-level signal (0.57–0.61). Whether "the unit detected is the source, not the
   values" holds for every family is open.
8. **TSMixup / uniform dataset sampling** (the exposure estimate: Weatherbench ≈ 0.02 to KDD ≈ 580 exposures per value)
   is the Chronos recipe. TiRex reuses Chronos data with TSMixup; TimesFM, Moirai and Toto sample differently (Toto adds
   random time offsets explicitly "to prevent memorization"). A3 (data regime) is therefore partly a recipe variable.

### 2.2 "Modality" explanations in the reviews that are architecture explanations in disguise

Literature-review-2's four conditions for a member/non-member gap in Δ:

| Condition | Stated as | Actually depends on | Status across our models |
|---|---|---|---|
| 1 Room (a foreign series can tell much about the target) | modality (past–future information saturates ∝ log T in TS vs power law in text) | also the **set-up**: with 128 values of own history the process is already identified (Butera 2026), so no architecture can show "room"; and the **context mechanism** (gluing vs group attention vs separator) | untested on any model without own history except T5; on Chronos-2 group rows vs prefix gave the same help term (0.50) |
| 2 Usability (the model can extract it in context) | modality-ish ("Chronos-T5 trained on single series") | **training recipe / architecture**: Chronos-2 was built to read other series | tested: help term 0.50 on Chronos-2 too; noise/other prefix work as well as same-dataset on TimesFM-2.5 and TiRex (synthetic prefix 0.76 vs 0.77). This one did *not* turn out to be architecture |
| 3 Signal vs noise (useful bits swamped by bits equal for M and NM) | modality (continuous data, local statistics dominate) | the **noise floor** is modality; the "bin width 0.0073 → several bits/value of noise" part is the Chronos tokeniser; quantile models have a different resolution (9–21 levels) | not separated anywhere yet |
| 4 Bookkeeping (tokenisation adds no prefix-dependent bits) | modality ("time series are rescaled") | **architecture**: whole-context mean (Chronos), first patch (TimesFM), per series (Chronos-2), first 30% (Moirai 2) | handled per model by a different convention; never shown to be irrelevant to the sign of the result |

Literature-review-1's ideas: A2 (size) and A3 (tokens per parameter, repetition, augmentation) are recipe/training
variables, not modality; A4 (gluing, rescaling) is architecture by its own description; B1 (smoothing) and C
(predictability) are genuinely about the data. Only A1's first half ("noise swamps raw likelihood") and C are clean
modality statements.

### 2.3 What the text literature's "consistency" actually is

CoDeC's 99.9% is over 13 models from five families (Pythia, GPT-Neo, RWKV-4, OLMo, Nemotron), so it does cross
backbones (RWKV-4 is a RNN, like TiRex is an xLSTM). But every one of them uses BPE subword tokens, next-token
cross-entropy, a categorical output and plain concatenation as the context mechanism. Text never varied tokenisation,
objective, output type or context mechanism. The consistency Ronald trusts is consistency along one axis (backbone) in
a benchmark where members and non-members are different datasets (CoDeC's unseen sets were published after training).
Independent stress tests show the "transfer" is fragile along other axes: CoDeC's scores fall with size and the unseen
GSM8K split scores above the seen one on OLMo-2 7B/13B (Zarzecki 2026); on near-IID Pile splits CoDeC flags train and
test alike; on clean checkpoint splits no sample-level attack (ReCaLL included) beats 0.5 from 70M to 2.8B
(CheckMIABench). So the honest comparison is not "text transfers, TS might not" but "text was tested on one axis and
transferred there with caveats; we have tested four axes".

## 3. The case AGAINST the worry: findings that already replicate across architectures (set-up A)

| Finding | Chronos-T5 (bins, CE, enc-dec) | Chronos-Bolt (patches, quantile, enc-dec) | Chronos-2 (patches, quantile, encoder + group attn) | TimesFM-2.5 (patches, quantile, decoder) | TiRex (patches, quantile, xLSTM) | Moirai-1 (patches, NLL mixture, masked encoder) |
|---|---|---|---|---|---|---|
| prefix share score > loss | 0.79–0.89 vs 0.54 | 0.74–0.78 vs 0.68 | 0.75–0.82 vs 0.59–0.64 | 0.63–0.77 vs 0.52–0.54 | 0.72–0.76 vs 0.68–0.70 (marginal) | **no**: 0.44–0.51 vs 0.60 |
| any prefix works as well as same-dataset (help term ≈ 0) | yes (relative AUC ≈ 0.5, all sizes) | not tested | yes (help term 0.50, all forms; noise 0.70) | yes (noise 0.75, other 0.74 vs 0.77) | yes (synthetic prefix 0.76 vs 0.77) | n/a (no signal) |
| IAAFT surrogate removes the seen advantage (regularity ≠ explanation) | 0.86 | – | 0.73 | 0.70 | 0.71 | 0.25 |
| randomised fine-tuning raises the score | E4 +0.20, p 0.001 | – | Q3 +0.12, p 0.012 | – | – | – |
| attention to context same for seen/unseen | E5 | – | Q4 | – | – | – |
| perturbing the target itself (no prefix) does nothing | 0.46–0.55 | – | 0.51 (small 0.56) | 0.63 | – | – |
| Con-ReCall fails | 0.53 | – | 0.62 | 0.34 | 0.43 | 0.36 |
| fresh 2026 sources false-alarm | 2/3 | 3/3 (inferred) | 2/3 | 0/3 | 3/3 | 3/3 |
| no-public-data models do not false-alarm | – | – | Synth 0.47–0.62 | – | – | Toto base 0.65–0.77 (lower than FT 0.75–0.89) |
| twin (same recipe, data differs) separates | – | – | Chronos-2 − Synth 0.77–0.80, p 0.0005 | – | 1.0 − 1.1: 0.76–0.83 on 8 datasets | – |

Reading: the core *detection* claim ("putting something in front of a familiar dataset lowers its score more, and the
drop is not the same-dataset help CoDeC describes, nor linear regularity, nor exact values") holds on four
architectures that differ in tokenisation (bins vs patches), objective (CE vs quantile), backbone (enc-dec, encoder-only,
decoder-only, recurrent) and context mechanism (gluing vs group attention). It fails on one (Moirai), and that failure is
informative: Moirai is the only non-Chronos model with an exact likelihood and the only masked encoder, and it has the
worst labels (27/10, LOTSA). The surrogate result is the strongest cross-architecture fact we own: a pre-registered,
pooled p < 0.001 across four models from three labs.

Also on the "against" side: the twin controls behave the same way in two families (Chronos-2/Synth, TiRex-1.0/1.1), and
the model-free blind baseline on dataset features is at chance for Chronos-2 and TimesFM (0.42, 0.17 leave-one-out), so
what replicates is not a dataset-property artefact.

## 4. Proposal: claims about the modality, not the model

### 4.1 Factorise the text-vs-TS gap

State every thesis claim with the factor it depends on, and name the model pair that isolates that factor.

| Factor | Levels we have | Pair that isolates it (same everything else) | Exists? |
|---|---|---|---|
| **Data regime** (exposure, repetition, augmentation, real vs synthetic) | real vs synthetic-only; one corpus added; randomised fine-tune; size ladder | Chronos-2 vs Chronos-2-Synth (same recipe, data differs); TiRex 1.0 vs 1.1-gifteval; TiRex-2 -zs vs -gp; E4 / Q3 randomised exposure; Chronos-T5 ×5, Moirai ×3 ladders | yes (A). TiRex-2 twin seen/unseen AUC not yet computed from `outputs/tw5_tirex2` (free) |
| **Tokenisation** (bins vs patches) | bins (T5), patches 16 (Bolt, Chronos-2), 32 (TimesFM, TiRex), multi (Moirai) | Chronos-T5 vs Chronos-Bolt: same T5 enc-dec backbone and lab, bins+CE → patches+quantile (corpus differs slightly; tokenisation and objective change together) | yes (A, Bolt with Chronos labels; 0.74–0.78 vs 0.89) |
| **Objective / output** (CE over bins vs quantile vs NLL mixture) | CE (T5), quantile (Bolt, Chronos-2, TimesFM, TiRex, Toto-2), NLL (Moirai-1) | cleanest: **one model, two scores**: Chronos-T5's categorical gives both a log-prob and a quantile loss (`other-models-plan.html` §5 proposes exactly this pilot); Moirai already has both (log-prob 0.36, quantile-based 0.44–0.55: both fail) | partly; needs the full categorical, check whether `logprobs/` stores it, else one short job |
| **Backbone** | enc-dec (T5, Bolt), encoder (Chronos-2), decoder (TimesFM, Toto), xLSTM (TiRex), masked encoder (Moirai) | Chronos-2 vs TimesFM-2.5 vs TiRex: all patches + quantiles + glued/matched prefix; differ only in backbone (and corpus) | yes (A): 0.75–0.82 / 0.63–0.77 / 0.72–0.76 |
| **Context mechanism** (gluing, separator, group attention) | glued (T5, Bolt, TimesFM, TiRex), REG + group attention (Chronos-2), variate mixer (TiRex-2) | **within Chronos-2**: prefix (0.75–0.80) vs group rows (0.77–0.81) vs covariates; within T5: gap / end-token tests | yes (A); TiRex-2 group mode not run |
| **Normalisation / bookkeeping** | whole-context mean (T5), per-series (Chronos-2), first patch (TimesFM), z-score (TiRex, Moirai) | within model: S1–S5 (T5, NH1); shared / matched / native (Chronos-2, TimesFM) | yes; the sign of the result depends on it in set-up B (T5) and the mean Δ depends on it in set-up A (quantile models) |
| **Set-up** (own history or not) | with (A), without (B) | T5 only: 0.79–0.89 (A) vs 0.73–0.82 (B, S5) vs ≈ 0.5 (B, S1–S4) | B exists only for T5 |

Rule for the writing: a sentence may say "time-series foundation models" only if the row it rests on has at least three
levels of backbone and two of tokenisation/objective, with the same sign. Otherwise it says "Chronos-T5" or "the
Chronos family".

### 4.2 Minimum replication set

Five models, each adding one factor level, all already run in set-up A with documented labels (PM1 seeds 3–4 and TW6):

| Model | What it adds | Status |
|---|---|---|
| Chronos-T5-large | bins, CE, exact likelihood, enc-dec, whole-context scaling; the mechanism work (E3–E6) and set-up B | done (A and B) |
| Chronos-2 (+ Synth twin) | patches, quantiles, encoder-only, per-series scaling, group attention; the data-regime control | done (A); twin done |
| TimesFM-2.5 | decoder-only, first-patch scaling, Google corpus (independent lab) | done (A); labels weak |
| TiRex 1.0 (+ 1.1 twin) | recurrent xLSTM, z-score, NXAI corpus; second twin | done (A); twin done on 8 datasets |
| Moirai-1.0 (base) | exact likelihood without bins, masked encoder, LOTSA; the negative case that bounds the claim | done (A), fails; explanation open (labels? masked objective? NLL?) |
| (Chronos-Bolt base) | isolates bins→patches inside the T5 family; no documented corpus | done (A) with Chronos labels only |

With these five the detection claim, the absent help term, the surrogate result and the false alarms are each supported
on ≥ 4 architectures and bounded by one counterexample. That is more architectural coverage than any text MIA paper.

What would still be new, in order of cost (all GPU jobs need approval; no fine-tuning; no own-history designs):

1. **Free (Mac, saved outputs):** (a) TiRex-2 -gp vs -zs seen/unseen AUC with the inferred labels from
   `outputs/tw5_tirex2`; (b) Moirai's failure anatomy: its per-dataset share vs Chronos-2's on the same 36 datasets, and
   whether Moirai's "seen" set (LOTSA) simply has no clean non-members; (c) interval width before/after fine-tuning on
   Chronos-2 (stored in Q3) as the quantile analogue of E5's sharpness; (d) quantile loss computed from Chronos-T5's
   categorical if the full distributions were saved, giving "same model, two objectives".
2. **One small job (Chronos-2 + Synth, minutes):** the `other-models-plan.html` §7 pilot, design B (one value in front,
   63 scored, independent scales). It is the only way to get set-up B on a second architecture without an own-history
   design. If it keeps the separation (want Chronos-2 > 0.5, Synth ≈ 0.5, foreign control ≈ 0.5), repeat on
   TimesFM-2.5, TiRex and Moirai with the same config (each minutes to tens of minutes). This turns NH2's "faithful
   CoDeC" from a T5 case study into a modality result, or shows it is T5-specific; either answer is a thesis sentence.
3. **One job, optional:** a second likelihood model that is not a masked encoder, to decide whether Moirai fails because
   of its objective or its backbone/labels: Lag-Llama (Student-t likelihood, decoder, 27 documented datasets, ~2.4M
   parameters) is the cheapest; Toto-1.0 (Student-T mixture, decoder) has a mostly private corpus, so labels are poor.

Not proposed: TimesFM-ICF (separator mechanism) unless the checkpoint is public; Toto-2.0 twin (uninformative: 33 vs 3);
any new fine-tune.

### 4.3 How to phrase the thesis claims

- "On TSFMs, a prefix in front of a target lowers its score more on datasets the model trained on; this holds on four
  architectures spanning bins/patches, CE/quantile, encoder–decoder/encoder/decoder/recurrent, glued/group-attention
  context, and fails on Moirai-1 (masked encoder, NLL mixture, LOTSA labels)." → modality claim with a stated boundary.
- "The separation is not the same-dataset help that CoDeC describes (help term ≈ 0.5 on Chronos-T5, Chronos-2,
  TimesFM-2.5, TiRex), not linear regularity (surrogate test, four models), and not exact values (2026 sources)." →
  modality claim.
- "Loss-based scores are at chance on Chronos-T5, Chronos-2 and TimesFM-2.5 but not on TiRex (0.68–0.70) or TimesFM-2.0
  (0.79–0.86)." → honest, model-dependent.
- "Without the target's own history (CoDeC's own set-up), the separation on Chronos-T5 survives (0.73–0.82) only under
  independent scaling, prefix membership carries no signal, and ReCaLL/Con-ReCall are at chance." → Chronos-T5 claim,
  explicitly, until the design-B pilot runs.
- "Mechanism: sharpness, copying, attention" → Chronos-T5 (and Chronos-2 for attention) claims.

## 5. Verdict for Ronald

Your worry is correct about the shape of the field: TSFMs differ in tokenisation, objective, output, normalisation and
context mechanism, and text MIA never varied any of those, so "it transferred across LLMs" is weaker evidence than it
looks. But it is mostly answered already for the main result: in the prefix + own-history set-up, the same signal, the
same absent help term, the same surrogate behaviour and the same false alarms appear on Chronos-T5, Chronos-2,
TimesFM-2.5 and TiRex, which cover four architectural axes, with Moirai-1 as the counterexample that bounds the claim.
Where the worry bites is the faithful-CoDeC (no-history) work and all mechanism work: those are Chronos-T5 only, and the
NH1 result that the signal exists under one of five scaling conventions is itself an architecture fact. So write the
detection claims as modality claims on the five-model set, write NH2/swap/mechanism as a Chronos-T5 case study, and ask
for one small Chronos-2 + Synth job (design B) to find out whether the case study generalises.
