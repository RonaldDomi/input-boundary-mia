"""Fast CPU sanity test suite guarding against every bug caught in the Round-1 & Round-2 audits.

Run locally in ~2 seconds:
    uv run python tests/test_sanity.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import eval_utils as EU
import framing_pool as P
import labels as LB
import run_align_then_attack as ATA
import run_combined_recipe as CR
import run_released_audit_v2 as R2


def test_stable_seed_deterministic():
    s1 = EU.stable_seed("taxi_30min", 0)
    s2 = EU.stable_seed("taxi_30min", 0)
    s3 = EU.stable_seed("taxi_30min", 1)
    assert s1 == s2 and s1 != s3, "stable_seed must be deterministic and seed-sensitive"


def test_cosine_lr_monotonic_small_base_lr():
    """Prevent Round-2 Bug #1: base_lr < 1e-6 must decay monotonically and NEVER ramp UP toward 1e-6."""
    for base_lr in (1e-4, 1e-5, 1e-6, 5e-7, 2e-7, 1e-7):
        total, warmup = 1000, 100
        lrs = [EU.cosine_lr(s, total, base_lr, warmup=warmup) for s in range(total)]
        # Warmup increases to base_lr
        assert lrs[0] < lrs[warmup - 1] <= base_lr * (1.0 + 1e-9)
        # Post-warmup decays monotonically and never exceeds base_lr
        post = lrs[warmup:]
        assert max(post) <= base_lr * (1.0 + 1e-9), f"LR exceeded base_lr={base_lr}: max={max(post)}"
        assert all(post[i] >= post[i + 1] - 1e-15 for i in range(len(post) - 1)), f"Non-monotonic decay at base_lr={base_lr}"
        assert post[-1] <= 0.1 * base_lr * (1.0 + 1e-3), f"Final LR too high at base_lr={base_lr}: {post[-1]}"
    # Standard base_lr=1e-4 still decays to 1e-6
    assert abs(EU.cosine_lr(1000, 1000, 1e-4, warmup=100) - 1e-6) < 1e-9


def test_timesfm_finite_mask_norm():
    """Leading NaN padding must NOT alter finite mean/std (preventing Bug #4 on short series)."""
    vals = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)
    padded = torch.cat([torch.full((12,), float("nan")), vals]).unsqueeze(0)
    unpadded = vals.unsqueeze(0)
    x_pad, loc_pad, sc_pad = EU.timesfm_norm_past(padded)
    x_raw, loc_raw, sc_raw = EU.timesfm_norm_past(unpadded)
    assert torch.allclose(loc_pad, loc_raw, atol=1e-6), f"loc mismatch: {loc_pad} vs {loc_raw}"
    assert torch.allclose(sc_pad, sc_raw, atol=1e-6), f"sc mismatch: {sc_pad} vs {sc_raw}"
    assert torch.allclose(x_pad[:, -4:], x_raw, atol=1e-6)
    assert (x_pad[:, :-4] == 0.0).all(), "NaN positions must become 0.0 AFTER finite-only normalization"


def test_per_model_released_labels():
    """Prevent Bug #1: TimesFM-2.0 and Moirai-1.1 must NEVER inherit Chronos-T5 labels, and taxi_1h must be absent."""
    assert all(m != "taxi_1h" for m, _ in R2.ALL_TWIN_PAIRS), "0-member taxi_1h must not be in ALL_TWIN_PAIRS"

    _, _, seen_tfm, unseen_tfm, twins_tfm = R2.splits_for_model("timesfm-2.0-500m")
    tfm_lbl = LB.load_model_labels("timesfm-2.0")
    assert all(tfm_lbl[d] == "seen" for d in seen_tfm), f"Non-seen leaked into TimesFM members: {seen_tfm}"
    assert all(tfm_lbl[d] == "unseen" for d in unseen_tfm), f"Non-unseen leaked into TimesFM nonmembers: {unseen_tfm}"
    assert all(tfm_lbl[m] == "seen" for m, _ in twins_tfm), f"Unseen twin leaked into TimesFM twins: {twins_tfm}"
    assert "mexico_city_bikes" not in [m for m, _ in twins_tfm]
    assert "uber_tlc_hourly" not in [m for m, _ in twins_tfm]
    assert "wind_farms_hourly" not in [m for m, _ in twins_tfm]

    moi_lbl = LB.load_model_labels("moirai-1.1")
    _, _, seen_m, unseen_m, twins_m = R2.splits_for_model("moirai-1.1-R-base")
    assert all(moi_lbl[d] == "seen" for d in seen_m)
    assert all(moi_lbl[d] == "unseen" for d in unseen_m)
    assert all(moi_lbl[m] == "seen" for m, _ in twins_m)
    assert "electricity_hourly" not in seen_m
    assert "nn5_daily" not in unseen_m


def test_delong_and_cluster_bootstrap():
    th_perf, se_perf = EU.delong_auc_se([10, 11, 12, 13], [1, 2, 3, 4])
    assert abs(th_perf - 1.0) < 1e-12 and abs(se_perf - 0.0) < 1e-12
    th_tie, _ = EU.delong_auc_se([5, 5, 5, 5], [5, 5, 5, 5])
    assert abs(th_tie - 0.5) < 1e-12
    pt, lo, hi = EU.dataset_cluster_bootstrap_ci([0.8, 0.9, 0.7, 0.85], [0.2, 0.3, 0.4, 0.25], n_boot=500, seed=0)
    assert abs(pt - 1.0) < 1e-12 and lo <= pt <= hi


def test_align_then_attack_bounds():
    """Prevent Round-2 Bug #3: TimesFM horizon <= 128 and u+1 strictly in-bounds without modulo wrap."""
    for kind, period in [("c3", 16), ("timesfm", 32)]:
        c = ATA.cycles_for_kind(kind, period)
        k = c * period
        assert c >= 2, "Need >=2 cycles for held-out phase estimation"
        assert (period - 1) + 1 < k, "u+1 must stay strictly inside [0, K)"
        if kind == "timesfm":
            assert P.H + (k - 1) <= 128, f"TimesFM horizon overflow: H={P.H}, K={k}"


def test_combined_recipe_step_matched_and_no_cap():
    """Prevent Round-1 Bug #2 and Round-2 Bug #4: no 3500 cap and identical n_pl across arms."""
    src = (ROOT / "src" / "run_combined_recipe.py").read_text()
    assert "3500)" not in src, "Hard 3500 step cap still present!"
    assert "assert plant_steps * n_pl >= len(p_pl)" in src
    for kind in ("c3", "t5", "timesfm"):
        eb1, npl1, _ = CR.arm_batch_spec("crop_only", kind)
        eb2, npl2, ga2 = CR.arm_batch_spec("combined_full", kind)
        assert npl1 == npl2 == 32, f"Step confound: n_pl differs ({npl1} vs {npl2})"
        assert eb1 == 64 and eb2 == 512 and ga2 == 8


def test_configs_schema_and_job_refs():
    """Prevent Round-2 Bug #2 & broken job links: all configs have required keys and all job refs exist."""
    cfg_dir = ROOT / "configs"
    cfgs = sorted(cfg_dir.glob("*.json"))
    assert len(cfgs) >= 10, f"Expected >=10 configs in configs/, found {len(cfgs)}"
    for p in cfgs:
        d = json.loads(p.read_text())
        for req in ("tag", "model", "out", "seeds"):
            assert req in d and d[req], f"Config {p.name} missing required key '{req}'"

    for sh in sorted((ROOT / "jobs").glob("*.sh")):
        txt = sh.read_text()
        assert not re.search(r"^\s*cd\s+/", txt, re.M), f"Hardcoded absolute path in {sh.name}"
        for ref in re.findall(r"src/[A-Za-z0-9_]+\.py", txt):
            assert (ROOT / ref).exists(), f"{sh.name} references missing script {ref}"
        for ref in re.findall(r"configs/[A-Za-z0-9_]+\.json", txt):
            assert (ROOT / ref).exists(), f"{sh.name} references missing config {ref}"


def test_zero_legacy_imports_in_active_src():
    """Active src/*.py must never import retired legacy modules."""
    retired = ("nh2_analysis", "measure_nohist", "measure_ts", "run_framing_text", "codec_q", "prefixes")
    for p in sorted((ROOT / "src").glob("*.py")):
        txt = p.read_text()
        for mod in retired:
            assert not re.search(rf"^\s*(import|from)\s+{mod}\b", txt, re.M), f"{p.name} still imports retired {mod}"


def test_make_figures_dynamic():
    """Prevent Bug #6: make_figures.py must have no old hardcoded badges/stars and must filter arm=='exact'."""
    src = (ROOT / "src" / "make_figures.py").read_text()
    assert "TPR@1% = 87%" not in src, "Hardcoded Moirai 87% badge still present!"
    assert "0.976)" not in src and "0.871)" not in src, "Hardcoded Fig 6B positive-control stars still present!"
    assert "trim_keepbos_8" in src, "Pythia-160M clean BOS trim key missing in make_figures.py!"
    assert 'sub.arm == "exact"' in src, "make_figures.py must explicitly filter arm=='exact'!"


def test_period_for_dataset():
    assert EU.period_for_dataset("taxi_30min_2026") == 48
    assert EU.period_for_dataset("nyc_taxi_2026") == 24
    assert EU.period_for_dataset("electricity_15min") == 96
    assert EU.period_for_dataset("nn5_daily") == 7
    assert EU.period_for_dataset("dominick") == 52


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} CPU sanity tests passed!")
