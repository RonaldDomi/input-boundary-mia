# CoDeC-T5: default settings

Fixed on 2026-10-16, before any CoDeC number on Chronos-T5 was computed. The main result uses these values on every dataset. Variations (below) are run on every dataset too and all of them are reported; nothing is chosen afterwards by looking at the seen/unseen separation. If the defaults are changed after a result has been seen, the change and its reason are reported.

There is no practice/test split: with fixed defaults and every variation reported, there is nothing to tune.

## Model

Chronos-T5 (`amazon/chronos-t5-small` for development, `amazon/chronos-t5-large` for results), float32.

## Targets (point 1)

| | default |
|---|---|
| target | one window per series: own history (encoder, not scored) + future (decoder, scored with the true previous values) |
| cut | the last H values (Chronos paper, Table 3) only for seen **in-domain** datasets; none for pretraining-only and unseen datasets |
| position | one seeded random position per series, drawn among valid positions: the future starts at index ≥ 128 (value 129 or later, so the own history fits and the future never lies in the first 64 values, which were never a training target), its future has no missing value, and the window is not completely flat |
| future length k | as much as the series allows, up to 64 (option C); at least 16. All per-step log-probs are stored, so fixed-k analyses cost nothing |
| series | a seeded random sample of 100 usable series per dataset |
| datasets | every dataset in `src/ts_data.py` with at least 100 targets; cousins reported as a separate group; zero-heavy series and datasets are kept |

## Encoder input (points 2–6)

| | default |
|---|---|
| own history L | **128 values** |
| scaling | **one scale for everything, set by the target's own history** (mean \|value\| of its 128 values). Context, own history and future are all binned with it, so the target's tokens are identical with and without context, and the context is expressed relative to the target (the model sees whether the other series is larger or smaller). Context values beyond ±15× the scale are clipped to the last bin; the share of clipped context values is reported |
| context | fills the rest of the 512 slots: **384 values**. Other targets' windows (own history + future, up to 192 values each), joined in a seeded random order (`context_order(n, i, run)`, the same function as on text), cut from the front at 384 values. With full-size windows this is 2 examples |
| separator | none: pieces are joined directly |
| end token | one end-of-sequence token after the own history, as Chronos does |
| runs | 5 context draws per target; Δ averaged over the runs |

## Score

- Δ per target = mean log-prob of its future with context − without (all future steps, no skip).
- CoDeC score of a dataset = share of targets with averaged Δ < 0 (the paper's score). Mean Δ is reported too.
- Seen vs unseen: dataset-level AUC (ties count 0.5), cousins excluded and shown separately.
- Baselines from the same run: loss (mean log-prob without context) and Min-K% (mean of the lowest 20% of future steps).

## Variations (run on all datasets, all reported)

- own history: 64 / 128 / 256
- context: 1 example / 2 examples / filled to the maximum
- separator: none / a gap of missing values / an end-of-sequence token
- future length: fixed k = 16 / 32 / 64 (from the stored steps)
- controls: context from an unrelated dataset; the same-dataset context shuffled in time
- model size: tiny / mini / small / base / large
