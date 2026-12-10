Draft for Ronald to edit and send (not sent). To: the corresponding author(s) of arXiv 2605.26161.

---

Subject: Reproducing TSFMAudit for a comparison: configuration questions and a few observations

Dear Dr. Li and co-authors,

I am a master's student at UZH (Agentic Systems Lab, ETH Zurich) working on training-free, dataset-level contamination
detection for time-series foundation models. TSFMAudit is the closest prior work, and I would like to compare against
it fairly, on your own benchmark and protocol. Thank you for releasing the code; it made this possible.

What I am doing:
- Running your released probes (`sft_chronos.py`, `sft_tirex.py`, `sft_timesfm.py` and the four references) from
  commit 81d16dfa, unmodified and for evaluation only (the code is not redistributed), on your 137-dataset pool,
  rebuilt from the Hugging Face GIFT-Eval / GIFT-Eval-Pretrain files with your loader's rules.
- Evaluating with your `sft_audit_eval.py` (rule S0 / FP-0, 30 repeats, family grouping), and comparing my method on
  the identical splits.

Three requests, if you are able to help:
1. The exact evaluator configuration behind Tables 2–3 (flags; default search or a fixed condition; the score list for
   "All Ref" / "All Ref+Det").
2. Your original `stat_sft/summary.csv`. ETS is deterministic, so it would let me check that my pool matches yours
   exactly. If possible, also the `summary.csv` / `epoch_metrics.csv` of the Chronos, TiRex and TimesFM probes.
3. Whether the Fig. 6 per-model points are the mean of per-split MCCs or pooled values.

A few observations from running the released code, in case they are useful. I may well be misreading something, and I
would be glad to be corrected:
- In `sft_chronos.py` the Chronos-Bolt pipeline is held as a plain attribute of `ChronosWrapper` (the pipeline is not
  an `nn.Module`), so the optimizer receives only the new `pred_head` (18,456 parameters). The released Bolt probe
  therefore trains a linear head on frozen features, which differs from the backbone fine-tuning described in §4.1.
- In `sft_moirai1.py` the encoder is called with a keyword (`target=`) that uni2ts's `TransformerEncoder.forward` does
  not accept; the exception branch then fits a head on the raw context, so the Moirai1 features may not involve
  Moirai1.
- The leaked/clean labels for Chronos/TiRex come from substring matching against `chronos_datasets_names.txt`. Compared
  with the Chronos paper's Table 3, several Benchmark-II (zero-shot) datasets are labelled leaked (e.g. covid_deaths,
  fred_md, m5, nn5_daily, tourism_monthly) and some training datasets are labelled clean (e.g. kdd_cup_2018,
  temperature_rain, london_smart_meters, rideshare, wind_farms) because of the "monash_"/"_with_missing" naming. I can
  send the full table with citations.
- `scripts/run_main.sh` passes `--config`, which the evaluator's argument parser does not define.

I will share my results with you before writing them up, and I would welcome your view on whether my run is faithful
to your method.

Best regards,
Ronald Domi
Master's student, University of Zurich / Agentic Systems Lab, ETH Zurich
