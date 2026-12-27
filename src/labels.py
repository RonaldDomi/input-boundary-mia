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
    if "timesfm-2.0" in name or "timesfm_2.0" in name:
        return load_model_labels("timesfm-2.0")
    if "timesfm" in name:
        return TIMESFM_25
    if "moirai-1.1" in name or "moirai_1.1" in name:
        return load_model_labels("moirai-1.1")
    if "moirai" in name:
        return load_model_labels("moirai-1.0")
    if "synth" in name:
        return CHRONOS_2_SYNTH
    if "chronos-2" in name or "chronos2" in name or "chronos-3" in name or "ts_q3" in name:
        return load_model_labels("chronos-2")
    if "chronos-bolt" in name:
        return load_model_labels("chronos-bolt")
    if "chronos-t5" in name:
        return load_model_labels("chronos-t5")
    raise ValueError(f"no labels for {model_name}")


def load_model_labels(model_key):
    """Load exact per-model seen/unseen/cousin/ambiguous labels from metadata/model_labels.csv.

    Also includes verified Monash `pedestrian_counts` status:
      - seen in Chronos-T5 / Chronos-Bolt / Chronos-2/3 (Chronos Table 3) and Moirai-1.1 (LOTSA Monash),
      - unseen in Chronos-2-Synth (synthetic only) and undocumented/excluded for TimesFM-2.0.
    """
    import csv
    from pathlib import Path

    key = str(model_key).lower()
    if "chronos-3" in key:
        key = "chronos-2"
    elif "chronos-t5" in key:
        key = "chronos-t5"
    elif "chronos-bolt" in key:
        key = "chronos-bolt"
    elif "chronos-2-synth" in key or "synth" in key:
        key = "chronos-2-synth"
    elif "timesfm-2.0" in key:
        key = "timesfm-2.0"
    elif "moirai-1.1" in key:
        key = "moirai-1.1"

    csv_path = Path(__file__).resolve().parent.parent / "metadata" / "model_labels.csv"
    out = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["model"].strip().lower() == key:
                out[row["dataset"].strip()] = row["label"].strip()
    if not out:
        raise ValueError(f"model_key={model_key!r} (resolved {key!r}) not found in {csv_path}")

    # Verified Monash pedestrian_counts (added after initial model_labels.csv generation)
    if key in ("chronos-t5", "chronos-bolt", "chronos-2", "moirai-1.1"):
        out.setdefault("pedestrian_counts", "seen")
    elif key == "chronos-2-synth":
        out.setdefault("pedestrian_counts", "unseen")
    else:
        out.setdefault("pedestrian_counts", "ambiguous")
    return out
