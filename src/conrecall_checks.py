"""Checks of the Con-ReCall setup on existing outputs (no new runs): is the member-prefix signal membership, or "the
target's own dataset vs another dataset"?

In the prefix runs (src/measure_prefix.py, jobs/recall_map.json) the member prefix of a seen dataset is its own data
and that of an unseen dataset is another (matched) dataset; the non-member prefix is the reverse (unseen: own data;
seen: its 2026 twin or a matched dataset). So "prefix membership x target membership" equals "own dataset vs not"
everywhere except in the seen datasets' non-member prefix (twin = same source vs matched = another dataset).

  1  cells by prefix kind: mean change per value (LL with prefix - alone) and share of targets hurt, per target label,
     prefix membership and prefix kind (own / twin / matched); the twin-vs-matched split of the seen datasets
     measures the cost of a foreign prefix with membership held fixed
  2  twin pairs at target level (the papers' setting: one source, members = old data, non-members = 2026 data, the
     same two prefixes for both): AUC(old > 2026) of each score and of LL alone (time-shift check)
  3  NH2's "other dataset" contexts: every target also got a context from one fixed partner dataset, foreign for
     everyone, with a partner label unrelated to the target's. Mean change per (target label, partner label) at the
     dataset level: if prefix membership mattered as Con-ReCall says, seen targets would be hurt less by seen
     partners and unseen targets less by unseen partners. Also "same" (own dataset) for the comparison.
  4  placebo (suggested by an independent review, 2026-11-18): a Con-ReCall-shaped score from NH2 contexts whose
     membership is unrelated to the target's: the own-dataset context ("same") goes into the slot the map gives the
     own prefix (seen: member slot, unseen: non-member slot), the foreign partner context ("other") into the other
     slot; (LL_nm-slot - LL_m-slot) / LL0. If it reaches the real Con-ReCall's AUC, the slotting explains it.
  5  paired gap within each seen dataset: LLnm - LLm (the own member prefix as reference) for twin vs matched
     non-member prefixes: flipping membership with the source fixed (twin) vs changing the source (matched)
  6  robust forms: Con-ReCall (g = 1) as dataset median instead of mean, and in difference form LLnm - LLm

    uv run python src/conrecall_checks.py <mini|small|base|large>   -> outputs/prefix_analysis/conrecall_checks_<size>.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh2_analysis import SEED, auc, perm_p  # noqa: E402
from prefix_analysis import MAP, SKIP, TWINS, mean_ll, target_table  # noqa: E402
from ts_data import ALL_DATASETS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "prefix_analysis"
LAB = {d: ALL_DATASETS[d]["label"] for d in MAP}


def nh2_changes(size, name):
    """Per target: mean over runs of LL(context) - LL(alone) for the 'same' and 'other' conditions, and the partner."""
    tag = f"chronos-t5-{size}"
    t = pq.read_table(ROOT / "outputs" / f"nh2_{size}_s5" / tag / "seed2" / "logprobs" / f"{name}.parquet",
                      columns=["target", "condition", "ctx_dataset", "logprobs"]).to_pandas()
    t = t[t.condition.isin(["none", "same", "other"])]
    t["ll"] = mean_ll(t["logprobs"])
    none = t[t.condition == "none"].set_index("target")["ll"]
    out = {}
    for c in ("same", "other"):
        g = t[t.condition == c]
        out[c] = (g.groupby("target")["ll"].mean() - none).mean()
        out[c + "_hurt"] = ((g.groupby("target")["ll"].mean() - none) < 0).mean()
    out["partner"] = t[t.condition == "other"]["ctx_dataset"].iloc[0]
    return out


def main(size):
    rng = np.random.default_rng(SEED)
    rep = [f"Con-ReCall checks, Chronos-T5-{size} (first value left out; one prefix shape per line; dataset = mean "
           f"over its kept targets, then mean over datasets)", ""]
    # 1. cells by prefix kind
    rows = []
    for name in MAP:
        if LAB[name] not in ("seen", "unseen"):
            continue
        W = target_table(size, name)
        for shape, g in W.groupby("shape"):
            for side in ("nm", "m"):
                d = (g[side] - g["ll0"]).groupby(g["target"]).mean()
                rows.append(dict(dataset=name, label=LAB[name], shape=shape, prefix="M" if side == "m" else "NM",
                                 kind=MAP[name][side]["kind"], change=d.mean(), hurt=(d < 0).mean()))
    C = pd.DataFrame(rows)
    rep.append("1. Cells by prefix kind: mean change per value / share hurt (number of datasets)")
    for shape in sorted(C["shape"].unique()):
        g = C[C["shape"] == shape].groupby(["label", "prefix", "kind"]).agg(change=("change", "mean"),
                                                                             hurt=("hurt", "mean"), n=("dataset", "size"))
        rep.append(f"  {shape}")
        for (lab, pre, kind), r in g.iterrows():
            rep.append(f"    {lab:6s} target, {pre:2s} prefix, {kind:8s}: {r.change:+.3f}  {r.hurt:4.0%}  ({r.n})")
        s = C[(C["shape"] == shape) & (C.label == "seen") & (C.prefix == "NM")]
        tw, mt = s[s.kind == "twin"]["change"], s[s.kind == "matched"]["change"]
        a, p = perm_p(tw, mt, rng)
        rep.append(f"    seen datasets, NM prefix: twin vs matched (same membership, other source): "
                   f"{tw.mean():+.3f} vs {mt.mean():+.3f}, AUC(twin hurt less) {a:.2f}, p {p:.3f}")
    # 2. twin pairs at target level
    rep += ["", "2. Twin pairs (old = member, 2026 = non-member; the same M and NM prefix for both): AUC(old > 2026)"]
    for old, new in TWINS:
        for shape in ("1x512", "2x256"):
            o, n = (target_table(size, d) for d in (old, new))
            o, n = (x[x["shape"] == shape].groupby("target")[["recall", "mprefix", "conrecall_1", "conrecall_0.5",
                                                              "ll0"]].mean() for x in (o, n))
            rep.append(f"  {old} vs {new}, {shape}: " + "  ".join(
                f"{c} {auc(o[c], n[c]):.2f}" for c in ["recall", "mprefix", "conrecall_1", "conrecall_0.5", "ll0"]))
    # 3. NH2 other-dataset contexts
    rows = []
    for name in MAP:
        if LAB[name] not in ("seen", "unseen"):
            continue
        r = nh2_changes(size, name)
        rows.append(dict(dataset=name, label=LAB[name], partner=r["partner"],
                         partner_label=ALL_DATASETS[r["partner"]]["label"], **{k: r[k] for k in r if k != "partner"}))
    N = pd.DataFrame(rows)
    N["partner_label"] = N.partner_label.where(N.partner_label.isin(["seen", "unseen"]), "other")
    rep += ["", "3. NH2 'other dataset' contexts (foreign for everyone): mean change per value / share hurt "
                "(number of datasets); 'same' = own dataset, for comparison"]
    for (lab, pl), g in N.groupby(["label", "partner_label"]):
        rep.append(f"    {lab:6s} target, {pl:6s} partner: other {g.other.mean():+.3f} {g.other_hurt.mean():4.0%}   "
                   f"same {g.same.mean():+.3f} {g.same_hurt.mean():4.0%}   ({len(g)})")
    for lab, own, oth in [("seen", "seen", "unseen"), ("unseen", "unseen", "seen")]:
        a, b = N[(N.label == lab) & (N.partner_label == own)], N[(N.label == lab) & (N.partner_label == oth)]
        A, p = perm_p(a.other, b.other, rng)
        rep.append(f"    {lab} targets: partner of the same label hurts less? AUC {A:.2f}, p {p:.3f} "
                   f"({len(a)} vs {len(b)} datasets)")
    A, p = perm_p(N[N.label == "seen"].other, N[N.label == "unseen"].other, rng)
    rep.append(f"    seen vs unseen targets, foreign context (other): AUC(seen hurt less) {A:.2f}; "
               f"own context (same): AUC {auc(N[N.label == 'seen'].same, N[N.label == 'unseen'].same):.2f}")
    # 4. placebo from NH2 contexts
    rows = []
    for name in MAP:
        if LAB[name] not in ("seen", "unseen"):
            continue
        tag = f"chronos-t5-{size}"
        t = pq.read_table(ROOT / "outputs" / f"nh2_{size}_s5" / tag / "seed2" / "logprobs" / f"{name}.parquet",
                          columns=["target", "condition", "logprobs"]).to_pandas()
        t = t[t.condition.isin(["none", "same", "other"])]
        t["ll"] = mean_ll(t["logprobs"])
        w = t.groupby(["target", "condition"])["ll"].mean().unstack()
        nm, m = (w["same"], w["other"]) if LAB[name] == "unseen" else (w["other"], w["same"])
        sc = (nm - m) / w["none"]
        rows.append(dict(label=LAB[name], mean=sc.mean(), median=sc.median()))
    P = pd.DataFrame(rows)
    rep += ["", "4. Placebo: Con-ReCall-shaped score from NH2 own-dataset vs foreign contexts (membership of the "
                "contexts unrelated to the target's), slotted as the map slots own prefixes"]
    for k in ("mean", "median"):
        rep.append(f"    AUC(seen > unseen), dataset {k}: {auc(P[P.label == 'seen'][k], P[P.label == 'unseen'][k]):.3f}")
    # 5. paired gap; 6. robust forms
    rep += ["", "5. Seen datasets, gap LLnm - LLm per dataset (own member prefix as reference): twin vs matched"]
    rows = []
    for name in MAP:
        if LAB[name] not in ("seen", "unseen"):
            continue
        W = target_table(size, name)
        for shape, g in W.groupby("shape"):
            t = g.groupby("target")[["nm", "m", "ll0", "conrecall_1"]].mean()
            rows.append(dict(dataset=name, label=LAB[name], shape=shape, kind=MAP[name]["nm"]["kind"], n=len(t),
                             gap=(t.nm - t.m).mean(), cr_mean=t.conrecall_1.mean(), cr_median=t.conrecall_1.median()))
    G = pd.DataFrame(rows)
    G = G[G.n >= 30]
    for shape in sorted(G["shape"].unique()):
        s_ = G[(G["shape"] == shape) & (G.label == "seen")]
        rep.append(f"  {shape}: twin {s_[s_.kind == 'twin'].gap.mean():+.3f} ({(s_.kind == 'twin').sum()}), "
                   f"matched {s_[s_.kind == 'matched'].gap.mean():+.3f} ({(s_.kind == 'matched').sum()})")
    rep += ["", "6. Con-ReCall (g = 1), AUC(seen > unseen) by dataset statistic"]
    for shape in sorted(G["shape"].unique()):
        g = G[G["shape"] == shape]
        f = lambda c: auc(g[g.label == "seen"][c], g[g.label == "unseen"][c])
        rep.append(f"  {shape}: mean {f('cr_mean'):.3f}   median {f('cr_median'):.3f}   difference form LLnm - LLm "
                   f"{f('gap'):.3f}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"conrecall_checks_{size}.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
