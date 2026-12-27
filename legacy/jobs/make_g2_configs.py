"""Configs for G2, planted documents at known doses in Pythia-70M (src/plant_text.py), the text side of G1. 2026-12-18.

Pool: the four CoDeC ablation datasets published after the Pile (Pythia never saw them). Background: MIMIR's Pile
member file. Scoring: the text CoDeC set-up of jobs/fig3.json (seed 0, up to 1,000 targets, one example in front,
5 draws, separator "\\n\\n"), on the base model and on the planted model.

    uv run python jobs/make_g2_configs.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL = ["colonial_memories", "global_news", "gsm8k", "amazon_reviews"]


def plant(out, datasets, n, batch):
    return dict(out=out, model="EleutherAI/pythia-70m", datasets=datasets, background="full_pile",
                doses=[0, 1, 4, 16, 64], n_targets=n, target_seed=0, group_seed=0, batch_size=batch,
                learning_rate=1e-4, seed=0)


def score(out, model, datasets, n, runs):
    return dict(model=model, dtype="float32", datasets=datasets, n_targets=n, target_seed=0, runs=runs,
                separator="\n\n", examples=[1], chars=[], shard_size=100, batch_tokens=65536, out=out)


def main():
    w = lambda name, c: (HERE / name).write_text(json.dumps(c, indent=2) + "\n")
    w("g2_plant.json", plant("outputs/g2_plant", POOL, 1000, 32))
    w("g2_score_base.json", score("outputs/g2_score/pythia-70m", "EleutherAI/pythia-70m", POOL, 1000, 5))
    w("g2_score_planted.json", score("outputs/g2_score/planted", "outputs/g2_plant/checkpoints/final", POOL, 1000, 5))
    small = ["colonial_memories", "gsm8k"]
    w("g2_plant_smoke.json", plant("outputs/g2_plant_smoke", small, 20, 8))
    w("g2_score_smoke.json", score("outputs/g2_score_smoke/planted", "outputs/g2_plant_smoke/checkpoints/final", small, 20, 2))


if __name__ == "__main__":
    main()
