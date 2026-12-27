"""Save the plots that live only inside notebooks (shown, never saved) as files in figures/<phase>/.

Reads each notebook's stored output (nothing is re-run): the k-th image output of a notebook goes to the path in
EXPORTS. Re-run after a notebook is re-executed to refresh the files.

    uv run python src/export_notebook_figures.py
"""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB, FIG = ROOT / "notebooks", ROOT / "figures"

# notebook -> [(phase folder, file name) for its 1st, 2nd, ... image output]
EXPORTS = {
    "token_position": [("1_codec_on_text", "token_position_delta_per_position.png"),
                       ("1_codec_on_text", "token_position_delta_per_position_zoom.png"),
                       ("1_codec_on_text", "token_position_single_texts_vs_average.png"),
                       ("1_codec_on_text", "token_position_1_vs_4_examples.png")],
    "fig9_poc": [("1_codec_on_text", "fig9a_poc_tiny.png"),
                 ("1_codec_on_text", "fig9b_poc_tiny.png")],
    "ts_intro": [("2_meeting_chronos_t5", "ts_intro_one_series.png"),
                 ("2_meeting_chronos_t5", "ts_intro_forecast.png"),
                 ("2_meeting_chronos_t5", "ts_intro_forecast_skipped_hours.png"),
                 ("2_meeting_chronos_t5", "ts_intro_logprob_per_step.png"),
                 ("2_meeting_chronos_t5", "ts_intro_history_length.png")],
    "chronos_explore": [("2_meeting_chronos_t5", "chronos_small_vs_large_forecast.png"),
                        ("2_meeting_chronos_t5", "chronos_seen_unseen_example_series.png"),
                        ("2_meeting_chronos_t5", "chronos_confidence_small_vs_large_per_dataset.png")],
    "codec_t5_first": [("3_codec_on_chronos_t5", "first_test_codec_score_per_dataset.png"),
                       ("3_codec_on_chronos_t5", "first_test_delta_histogram.png"),
                       ("3_codec_on_chronos_t5", "first_test_mean_delta_per_dataset.png"),
                       ("3_codec_on_chronos_t5", "first_test_kinds_of_context.png")],
    "codec_t5_steps": [("3_codec_on_chronos_t5", "steps1_per_piece_vs_shared_scale.png"),
                       ("3_codec_on_chronos_t5", "steps2_context_length.png"),
                       ("3_codec_on_chronos_t5", "steps5_relative_to_noise_and_shuffled.png"),
                       ("3_codec_on_chronos_t5", "steps5b_relative_to_noise_and_shuffled_shared_scale.png"),
                       ("3_codec_on_chronos_t5", "steps6_small_vs_large.png")],
    "context_effects": [("3_codec_on_chronos_t5", "context_effects_inputs.png"),
                        ("3_codec_on_chronos_t5", "context_effects_mean_delta_per_input.png"),
                        ("3_codec_on_chronos_t5", "context_effects_vs_length.png"),
                        ("3_codec_on_chronos_t5", "context_effects_per_future_step.png")],
    "fragility_confounds": [("3_codec_on_chronos_t5", "e1_fragility_vs_regularity.png"),
                            ("3_codec_on_chronos_t5", "e1_auc_after_controls.png")],
    "t5_results": [("3_codec_on_chronos_t5", "e2_auc_vs_model_size.png"),
                   ("3_codec_on_chronos_t5", "e2_mean_delta_seen_vs_unseen.png"),
                   ("3_codec_on_chronos_t5", "e3_trained_vs_heldout_part.png"),
                   ("3_codec_on_chronos_t5", "e4_fine_tuning_dose_response.png"),
                   ("3_codec_on_chronos_t5", "e6_target_perturbation_vs_context.png")],
    "e5_mechanism": [("3_codec_on_chronos_t5", "e5_attention_to_context_per_layer.png")],
    "q_explore": [("4_quantile_models", "q_explore_chronos2_forecast.png"),
                  ("4_quantile_models", "q_explore_prefix_vs_group.png")],
}


def images(notebook):
    nb = json.loads((NB / f"{notebook}.ipynb").read_text())
    return [base64.b64decode(o["data"]["image/png"]) for c in nb["cells"] if c["cell_type"] == "code"
            for o in c.get("outputs", []) if "image/png" in o.get("data", {})]


def main():
    n = 0
    for notebook, targets in EXPORTS.items():
        found = images(notebook)
        assert len(found) == len(targets), f"{notebook}: {len(found)} images, {len(targets)} names"
        for png, (phase, name) in zip(found, targets):
            path = FIG / phase / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png)
            n += 1
    print(f"{n} figures written to {FIG}")


if __name__ == "__main__":
    main()
