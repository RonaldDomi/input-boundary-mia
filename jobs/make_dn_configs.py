"""Configs for the denoising test (DN1) and the target-edit sweep (ES1), 2026-12-18 (docs/missing-counterparts.md rows
20-21). Both copy the NH2 main run (jobs/nh2_small_s5.json: datasets, target seed 2, up to 1,000 targets, S5 scale,
context pairing), so outputs/nh2_small_s5 is the raw baseline with the same targets and contexts.

DN1: one context in front (condition same, 5 draws), with a centred moving average of 5 or 15 values applied to the
     target only, the context only, or both (= the whole dataset denoised).
ES1: no context; the target alone, raw and with value 32 moved by -2, -1, -0.5, +0.5, +1, +2 standard deviations.

    uv run python jobs/make_dn_configs.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NH2 = json.loads((HERE / "nh2_small_s5.json").read_text())


def base(out, models):
    c = {k: v for k, v in NH2.items() if k not in ("parts",)}
    c.update(out=out, models=models, conditions=["same"], parts={})
    return c


def main():
    for apply in ["target", "context", "both"]:
        for w in [5, 15]:
            c = base(f"outputs/dn1_{apply}_w{w}", ["amazon/chronos-t5-small"])
            c["smooth"] = dict(window=w, target=apply in ("target", "both"), context=apply in ("context", "both"))
            (HERE / f"dn1_{apply}_w{w}.json").write_text(json.dumps(c, indent=2) + "\n")
    c = base("outputs/es1_edits", ["amazon/chronos-t5-small", "amazon/chronos-t5-large"])
    c.update(runs=0, conditions=[],
             edits=[dict(name=f"edit_{'m' if a < 0 else 'p'}{abs(a):g}", size=a) for a in [-2, -1, -0.5, 0.5, 1, 2]])
    (HERE / "es1_edits.json").write_text(json.dumps(c, indent=2) + "\n")
    smoke = dict(c, out="outputs/es1_smoke", models=["amazon/chronos-t5-small"], n_targets=20,
                 datasets=c["datasets"][:2])
    (HERE / "es1_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
    smoke = json.loads((HERE / "dn1_both_w5.json").read_text())
    smoke.update(out="outputs/dn1_smoke", n_targets=20, runs=2, datasets=smoke["datasets"][:2])
    (HERE / "dn1_smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")


if __name__ == "__main__":
    main()
