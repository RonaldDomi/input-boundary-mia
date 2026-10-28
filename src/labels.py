"""Seen / unseen / cousin labels of the 34 datasets, per model (docs/quantile-plan.md, section 3).

  seen       in the model's documented training data
  unseen     not in it, no close relative among the seen datasets
  cousin     not in it, but the same source or collection as a seen dataset (left out of AUCs)
  ambiguous  the same data at another frequency is in the training data (left out of AUCs)

Sources: Chronos-T5 = Table 3 of arXiv 2403.07815 (ts_data.CATALOGUE); Chronos-2 = Table 6 of arXiv 2510.15821;
Chronos-2-Synth = synthetic data only; TimesFM-2.5 = its model card (GiftEvalPretrain, Wikipedia pageviews,
Google Trends, synthetic), matched by name against the GiftEvalPretrain directory listing (2026-10-28).
Fine-tuned checkpoints keep the labels of the model they start from (treated datasets are marked by the analysis).
"""

from ts_data import CATALOGUE

CHRONOS_T5 = {name: c["label"] for name, c in CATALOGUE.items()}

CHRONOS_2 = {**CHRONOS_T5, "rideshare": "unseen"}          # rideshare is not in Chronos-2's Table 6

CHRONOS_2_SYNTH = {name: ("cousin" if label == "cousin" else "unseen") for name, label in CHRONOS_2.items()}

TIMESFM_25 = {name: "unseen" for name in CATALOGUE}
TIMESFM_25.update({
    # in GiftEvalPretrain (name in brackets)
    "taxi_30min": "seen", "uber_tlc_hourly": "seen", "uber_tlc_daily": "seen",
    "rideshare": "seen",           # rideshare_with_missing
    "traffic": "seen",             # traffic_hourly
    "m5": "seen", "fred_md": "seen",
    "nn5_daily": "seen",           # nn5_daily_with_missing
    "tourism_monthly": "seen",
    "m3_monthly": "seen",          # monash_m3_monthly
    "weather": "seen",
    # close relatives in GiftEvalPretrain
    "kdd_cup_2018": "cousin",      # beijing_air_quality / china_air_quality (same stations and period, in part)
    "temperature_rain": "cousin",  # weather (Australian BOM data, the same source)
    # the same data at another frequency is in GiftEvalPretrain
    "taxi_1h": "ambiguous",        # taxi_30min
    "wind_farms_hourly": "ambiguous", "wind_farms_daily": "ambiguous",   # aggregates of the minutely wind_farms_with_missing
})


def labels_for(model_name):
    """The label table for a model name or checkpoint path (fine-tuned Chronos-2 checkpoints -> Chronos-2)."""
    name = str(model_name).lower()
    if "timesfm" in name:
        return TIMESFM_25
    if "synth" in name:
        return CHRONOS_2_SYNTH
    if "chronos-2" in name or "chronos2" in name or "ts_q3" in name:
        return CHRONOS_2
    if "chronos-t5" in name:
        return CHRONOS_T5
    raise ValueError(f"no labels for {model_name}")
