"""Two-Stage 'Phase-Align, Then Attack' Protocol Validation (Claim #5 End-to-End Check).

Tests whether inferring the hidden patch phase on HELD-OUT shift cycles (cycles 1..C-1, zero
selection bias!) and then running standard downstream MIAs aligned to that phase on cycle 0
rescues blind-cut MIAs on patched continuous models (Chronos-3 p=16 and TimesFM-2.0 p=32):

  Conditions compared for each downstream MIA (Raw Loss, Oracle Ref-Loss, Shift-1):
    1. naive_blind_cut      : auditor queries at an unknown random offset u ~ Unif{0..P-1}
    2. phase_aligned_ours   : Stage 1 infers u_hat = argmin_r xbar_r from held-out cycles 1..C-1;
                              Stage 2 evaluates downstream MIA aligned to u_hat on cycle 0!
    3. oracle_phase_aligned : auditor knows exact hidden phase u_secret on the same shifted target
    4. oracle_exact_window  : upper bound where auditor also knows the exact training target window y[s:s+H]
    5. multiphase_avg       : uniform average across all P phases in cycle 0 (fallback when unaligned)

  Also runs on a random-crop negative control (`bridge_*_3seed/crop_s0`) to verify that under
  random cropping, phase alignment no longer spikes above chance and multi-phase averaging matches it.

    uv run python src/run_align_then_attack.py
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import c3_score as C3
import eval_utils as EU
import framing_pool as P
import run_framing_tsfm as FTS
from run_record import RunRecord

OUT_DIR = Path(os.environ.get("ALIGN_ATTACK_OUT", "outputs/align_then_attack"))


def cycles_for_kind(kind: str, period: int) -> int:
    """Return number of shift cycles C >= 2 staying strictly within model horizon limits.

    TimesFM-2.0 outputs a fixed max horizon of 128 steps; with P.H=64 and P=32,
    C=2 gives K=64 shifts (d in 0..63), so max required forecast horizon is 64+63 = 127 <= 128.
    Chronos-3 (P=16) uses C=4 (K=64 shifts, max horizon 127).
    """
    return 2 if kind == "timesfm" else 4


def _stratified_sub(df, n_each=150, seed=42):
    """Stratified balanced sample of members (dose=64) and non-members (dose=0) across all datasets."""
    rng = np.random.default_rng(seed)
    parts = []
    for dose_val in (64, 0):
        sub_d = df[df.dose == dose_val]
        ds_list = sorted(sub_d.dataset.unique())
        per_ds = max(1, n_each // max(1, len(ds_list)))
        chosen = []
        leftover = []
        for ds in ds_list:
            g = sub_d[sub_d.dataset == ds]
            idx = rng.permutation(len(g))
            take = min(per_ds, len(g))
            chosen.append(g.iloc[idx[:take]])
            if take < len(g):
                leftover.append(g.iloc[idx[take:]])
        picked = pd.concat(chosen, ignore_index=True)
        if len(picked) < n_each and leftover:
            rem = pd.concat(leftover, ignore_index=True)
            extra = min(n_each - len(picked), len(rem))
            picked = pd.concat([picked, rem.iloc[rng.choice(len(rem), extra, replace=False)]], ignore_index=True)
        parts.append(picked.iloc[:n_each])
    return pd.concat(parts, ignore_index=True)


def _metrics(m_vals, n_vals):
    m = np.asarray(m_vals, dtype=np.float64); m = m[np.isfinite(m)]
    n = np.asarray(n_vals, dtype=np.float64); n = n[np.isfinite(n)]
    th, se = EU.delong_auc_se(m, n)
    thr = float(np.quantile(n, 0.99))
    return dict(auc=th, se=se, tpr1=float((m > thr).mean()))


def eval_protocol_one(tag, kind, base_id, ckpt_path, period, arm_label, df, series_of, device, n_each=150):
    n_cycles = cycles_for_kind(kind, period)
    K = n_cycles * period
    assert n_cycles >= 2, "Need at least 2 cycles so cycle 1..C-1 is strictly held out from cycle 0"
    if kind == "timesfm":
        assert P.H + (K - 1) <= 128, f"TimesFM horizon overflow: H={P.H}, K={K}"

    sub = _stratified_sub(df, n_each=n_each, seed=EU.stable_seed(f"{tag}:{arm_label}:sub", 42))
    is_mem = (sub.dose == 64).to_numpy()
    N = len(sub)

    rng = np.random.default_rng(EU.stable_seed(f"{tag}:{arm_label}", 42))
    # Auditor starts at unknown secret offset u_secret ~ Unif{0..P-1} ahead of s.
    # Sweeping left shifts d = 0..K-1 lands on s mod P whenever d % P == u_secret.
    u_secret = rng.integers(0, period, size=N)

    past_u, fut_u = [], []
    past_ex, fut_ex = [], []
    for i, r in enumerate(sub.itertuples(index=False)):
        y = series_of[r.dataset][r.series]
        s0 = int(r.start)
        s_aud = s0 + int(u_secret[i])
        past_u.append(y[s_aud - P.L: s_aud])
        fut_u.append(y[s_aud: s_aud + P.H])
        past_ex.append(y[s0 - P.L: s0])
        fut_ex.append(y[s0: s0 + P.H])

    past_all = np.stack(past_u).astype(np.float32)
    fut_all = np.stack(fut_u).astype(np.float64)
    loc_all, sc_all = C3.loc_scale(past_all.astype(np.float64))
    yn_all = C3.norm(fut_all, loc_all, sc_all)

    past_ex_all = np.stack(past_ex).astype(np.float32)
    fut_ex_all = np.stack(fut_ex).astype(np.float64)
    loc_ex, sc_ex = C3.loc_scale(past_ex_all.astype(np.float64))
    yn_ex = C3.norm(fut_ex_all, loc_ex, sc_ex)

    def sweep_losses(model_id):
        bk = FTS.load_backend(kind, model_id, device)
        bk["model"].eval()
        lv = bk["levels"]; i9 = C3.subset(lv, C3.LV9); lv9 = lv[i9]
        bs = 64 if kind == "timesfm" else 128
        mat = np.empty((N, K), dtype=np.float64)
        for d in range(K):
            inp = past_all if d == 0 else past_all[:, :-d]
            q = FTS._forecast_q(bk, inp, P.H + d, bs)[:, :, d: d + P.H]
            mat[:, d] = C3.pinball(yn_all, C3.norm(q, loc_all, sc_all)[:, i9], lv9).mean(1)
        # True exact-window upper bound (d=0 and d=1 on the exact training target y[s:s+H])
        q_ex0 = FTS._forecast_q(bk, past_ex_all, P.H, bs)
        ex0 = C3.pinball(yn_ex, C3.norm(q_ex0, loc_ex, sc_ex)[:, i9], lv9).mean(1)
        q_ex1 = FTS._forecast_q(bk, past_ex_all[:, :-1], P.H + 1, bs)[:, :, 1: 1 + P.H]
        ex1 = C3.pinball(yn_ex, C3.norm(q_ex1, loc_ex, sc_ex)[:, i9], lv9).mean(1)
        del bk; torch.cuda.empty_cache()
        return mat, ex0, ex1

    base_mat, bs_ex0, _ = sweep_losses(base_id)
    pl_mat, pl_ex0, pl_ex1 = sweep_losses(str(ckpt_path))

    # Stage 1: Infer u_hat STRICTLY from HELD-OUT shift cycles 1..C-1 (d in [P, C*P)) -> ZERO selection bias on cycle 0
    heldout = pl_mat[:, period:]  # shape (N, (C-1)*P)
    log_h = np.log(np.maximum(heldout, 1e-8))
    t = np.arange(log_h.shape[1], dtype=np.float64)
    t_c = t - t.mean()
    slope = (log_h @ t_c) / (t_c @ t_c)
    det = log_h - log_h.mean(axis=1, keepdims=True) - slope[:, None] * t_c[None, :]
    folded = det.reshape(N, n_cycles - 1, period).mean(axis=1)  # (N, P)
    u_hat = np.argmin(folded, axis=1)
    phase_acc_mem = float((u_hat[is_mem] == u_secret[is_mem]).mean())
    phase_acc_non = float((u_hat[~is_mem] == u_secret[~is_mem]).mean())

    # Stage 2: Score downstream MIAs strictly on cycle 0 (d in [0, P))
    # Off-grid +1 neighbor uses u + 1 directly (safe since u <= P-1 and K >= 2*P; avoids P-1 -> 0 wrap-around!)
    idx_row = np.arange(N)
    pl_blind = pl_mat[:, 0]
    bs_blind = base_mat[:, 0]
    pl_blind_p1 = pl_mat[:, 1]

    pl_aln = pl_mat[idx_row, u_hat]
    bs_aln = base_mat[idx_row, u_hat]
    pl_aln_off = pl_mat[idx_row, u_hat + 1]

    pl_ora = pl_mat[idx_row, u_secret]
    bs_ora = base_mat[idx_row, u_secret]
    pl_ora_off = pl_mat[idx_row, u_secret + 1]

    pl_avg = pl_mat[:, :period].mean(axis=1)
    bs_avg = base_mat[:, :period].mean(axis=1)

    tests = [
        ("raw_loss", "naive_blind_cut", -pl_blind),
        ("raw_loss", "phase_aligned_ours", -pl_aln),
        ("raw_loss", "oracle_phase_aligned", -pl_ora),
        ("raw_loss", "oracle_exact_window", -pl_ex0),
        ("raw_loss", "multiphase_avg", -pl_avg),
        ("ref_loss_oracle", "naive_blind_cut", -np.log(np.maximum(pl_blind, 1e-8) / np.maximum(bs_blind, 1e-8))),
        ("ref_loss_oracle", "phase_aligned_ours", -np.log(np.maximum(pl_aln, 1e-8) / np.maximum(bs_aln, 1e-8))),
        ("ref_loss_oracle", "oracle_phase_aligned", -np.log(np.maximum(pl_ora, 1e-8) / np.maximum(bs_ora, 1e-8))),
        ("ref_loss_oracle", "oracle_exact_window", -np.log(np.maximum(pl_ex0, 1e-8) / np.maximum(bs_ex0, 1e-8))),
        ("ref_loss_oracle", "multiphase_avg", -np.log(np.maximum(pl_avg, 1e-8) / np.maximum(bs_avg, 1e-8))),
        ("shift1_probe", "naive_blind_cut", np.log(np.maximum(pl_blind_p1, 1e-8) / np.maximum(pl_blind, 1e-8))),
        ("shift1_probe", "phase_aligned_ours", np.log(np.maximum(pl_aln_off, 1e-8) / np.maximum(pl_aln, 1e-8))),
        ("shift1_probe", "oracle_phase_aligned", np.log(np.maximum(pl_ora_off, 1e-8) / np.maximum(pl_ora, 1e-8))),
        ("shift1_probe", "oracle_exact_window", np.log(np.maximum(pl_ex1, 1e-8) / np.maximum(pl_ex0, 1e-8))),
    ]
    rows = []
    for attack, mode, sc in tests:
        m = _metrics(sc[is_mem], sc[~is_mem])
        rows.append(dict(
            model=tag, arm=arm_label, period=period, n_cycles=n_cycles, attack=attack, alignment=mode,
            auc=m["auc"], se=m["se"], tpr1=m["tpr1"],
            phase_acc_mem=phase_acc_mem, phase_acc_non=phase_acc_non, phase_chance=1.0 / period,
        ))
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(script="src/run_align_then_attack.py", out=str(OUT_DIR))

    with RunRecord(OUT_DIR, cfg) as record:
        t0 = time.time()
        df, series_of = P.build_benchmark(group_seed=0)
        specs = [
            ("chronos-3-small", "c3", "amazon/chronos-3-small", Path("outputs/gated_ladder_c3/exact_s0/checkpoint"), 16, "exact"),
            ("chronos-3-small", "c3", "amazon/chronos-3-small", Path("outputs/bridge_c3_3seed/crop_s0/checkpoint"), 16, "random_crop"),
            ("timesfm-2.0-500m", "timesfm", "google/timesfm-2.0-500m-pytorch", Path("outputs/gated_ladder_timesfm/exact_s0/checkpoint"), 32, "exact"),
            ("timesfm-2.0-500m", "timesfm", "google/timesfm-2.0-500m-pytorch", Path("outputs/bridge_timesfm_3seed/crop_s0/checkpoint"), 32, "random_crop"),
        ]
        rows = []
        for tag, kind, bid, ckpt, period, arm_lbl in specs:
            if not (ckpt / "config.json").exists():
                print(f"  [skip] missing checkpoint {ckpt}", flush=True)
                continue
            print(f"\n=== Align-Then-Attack: {tag} [{arm_lbl}] (p={period}, C={cycles_for_kind(kind, period)}) ===", flush=True)
            rows.extend(eval_protocol_one(tag, kind, bid, ckpt, period, arm_lbl, df, series_of, device))
        res = pd.DataFrame(rows)
        res.to_csv(OUT_DIR / "align_then_attack.csv", index=False)
        txt = res.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n"
        (OUT_DIR / "report.txt").write_text(txt)
        record.note("elapsed_min", round((time.time() - t0) / 60, 2))
        print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
