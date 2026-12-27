"""Negative control for the share score (Maini 2024's two-non-member-sets check), 2026-12-18. Reads outputs/ only.

Both sets below are non-members of Chronos-T5-small, so a membership test must give AUC near 0.5 between them. The
NH2 non-members (23, outputs/nh2_small_s5) are compared with the 12 NH3 datasets (outputs/nh3_twelve_s5), and with
the 8 of those that are 2026 twins of member sources. Same score as the NH2 primary (share score, global contexts,
first value left out, datasets with at least 30 targets).

    uv run python src/negative_control.py   -> outputs/negative_control/report.txt
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nh2_analysis as NA  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TWINS = ["uber_tlc_hourly_2026", "uber_tlc_daily_2026", "taxi_30min_2026", "pedestrian_counts_2026", "ushcn_daily_2026",
         "temperature_rain_2026", "kdd_cup_london_2026", "wind_farms_hourly_2026"]


def main():
    out = ROOT / "outputs" / "negative_control"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    D2, _ = NA.scores(ROOT / "outputs" / "nh2_small_s5", "chronos-t5-small", 1)
    D3, _ = NA.scores(ROOT / "outputs" / "nh3_twelve_s5", "chronos-t5-small", 1)
    A = D2[D2.label.isin(["seen", "unseen"]) & (D2.n >= 30)]
    mem, non = A[A.label == "seen"].share, A[A.label == "unseen"].share
    B = D3[D3.n >= 30]
    m12, tw = B.share, B[B.dataset.isin(TWINS)].share
    rows = [("members (20) vs NH2 non-members (23): the NH2 primary", NA.perm_p(mem, non, rng, 20_000)),
            ("NH3 non-members (12) vs NH2 non-members (23): negative control", NA.perm_p(m12, non, rng, 20_000)),
            (f"2026 twins ({len(tw)}) vs NH2 non-members (23): negative control", NA.perm_p(tw, non, rng, 20_000)),
            ("members (20) vs NH3 non-members (12)", NA.perm_p(mem, m12, rng, 20_000))]
    rep = ["Negative control: share score AUC between sets that are all non-members (expected 0.5), Chronos-T5-small, S5", ""]
    rep += [f"  {n:66s} AUC {a:.3f}  p {p:.4f}" for n, (a, p) in rows]
    (out / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
