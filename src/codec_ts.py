"""CoDeC on Chronos-T5: the encoder input with context, and the log-probs of the future.

For each target (own history + future, from ts_data.select_targets):
  1. baseline:   log-probs of the future given the own history
  2. in context: the same, with windows of other targets of the dataset in front of the own history
  3. delta:      mean in-context log-prob - mean baseline log-prob (codec.delta with skip=0)

Scaling (docs/codec-t5-defaults.md): one scale, the mean |value| of the target's own history, bins the
context, the own history and the future. The target's tokens are therefore identical with and without
context; context values beyond 15x the scale fall into the last bin.

    tok, model = load_model("amazon/chronos-t5-small")
    rows, pairs = build_pairs(tok, targets, conditions=[("values", 384)], runs=5)
    logprobs = future_logprobs(model, pairs)
"""

import numpy as np
import torch
from chronos import ChronosPipeline

from ts_data import OWN

MAX_INPUT = 512   # Chronos-T5's encoder: at most 512 values, plus one end token


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def context_order(n, target_index, run):
    """Random permutation of all other indices in 0..n-1 for a given target and run."""
    others = [j for j in range(n) if j != target_index]
    rng = np.random.default_rng([target_index, run])
    return rng.permutation(others).tolist()


def delta(context_logprobs, baseline_logprobs, skip=10):
    """Change in mean confidence on one target: positive = the context helped."""
    return float(np.mean(context_logprobs[skip:]) - np.mean(baseline_logprobs[skip:]))


def codec_score(deltas):
    """Fraction of targets whose confidence dropped with context."""
    return float(np.mean(np.asarray(deltas) < 0))


def clipped_share(tok, ids, mask):
    """Share of real value tokens that fell into the lowest or highest bin (beyond +-15 x scale)."""
    real = mask & (ids != tok.config.eos_token_id)
    if not real.any():
        return 0.0
    lo, hi = tok.config.n_special_tokens, tok.config.n_tokens - 1
    return float(np.mean((ids[real] == lo) | (ids[real] == hi)))


def encode(tok, ctx, history, target, scale, ctx_len, ctx_scale=None):
    """Encoder ids/mask for [ctx][history][end] and target labels, binned with a shared scale."""
    eos = tok.config.eos_token_id
    parts_ids, parts_mask = [], []
    n_ctx = 0
    if ctx is not None and len(ctx):
        c = ctx[-ctx_len:]
        ci, cm = bin_values(tok, c, scale if ctx_scale is None else ctx_scale)
        parts_ids.append(ci)
        parts_mask.append(cm)
        n_ctx = int(cm.sum())
        ctx_clip = clipped_share(tok, ci, cm)
    else:
        ctx_clip = 0.0
    if history is not None and len(history):
        hi, hm = bin_values(tok, history, scale)
        parts_ids.append(hi)
        parts_mask.append(hm)
    ids = np.concatenate(parts_ids + [np.array([eos])]).astype(np.int64)
    mask = np.concatenate(parts_mask + [np.array([True])]).astype(bool)
    lab, lm = bin_values(tok, target, scale)
    return ids, mask, lab.astype(np.int64), n_ctx, ctx_clip, clipped_share(tok, lab, lm)


def load_model(name, device=None, dtype=torch.float32):
    """Chronos's tokenizer (scale + bins) and the plain transformers T5 model."""
    pipe = ChronosPipeline.from_pretrained(name, dtype=dtype, device_map=device or pick_device())
    return pipe.tokenizer, pipe.model.model.eval()


def own_scale(history):
    """Chronos's scale: mean |value| of the observed values, 1 if that is not positive."""
    values = np.abs(history[~np.isnan(history)])
    scale = float(values.mean()) if len(values) else 0.0
    return scale if scale > 0 else 1.0


def bin_values(tok, values, scale):
    """Token IDs and attention mask for values binned with a given scale (missing values: padding, masked)."""
    ids, mask, _ = tok._input_transform(torch.tensor(np.asarray(values, dtype=np.float32))[None],
                                        scale=torch.tensor([scale]))
    return ids[0].numpy(), mask[0].numpy()


# ---------------------------------------------------------------- contexts

def values_context(targets, order, n_values):
    """Exactly n_values values of context: windows of other targets in this order, cut from the front.

    The time-series version of codec.char_context: the first window of the order sits closest to the target.
    Returned as separate pieces (one per series, earliest first; the first one cut), so that separators and
    per-piece scales apply between series. With one shared scale and no separator, the tokens are the same
    as for the pieces joined into one array.
    """
    pieces, total = [], 0
    for j in order:
        pieces.insert(0, targets.window(j))
        total += len(pieces[0])
        if total >= n_values:
            break
    if pieces and total > n_values:
        pieces[0] = pieces[0][total - n_values:]
    return pieces


def examples_context(targets, order, k):
    """k whole windows of other targets (nearest to the target first)."""
    return [targets.window(j) for j in order[:k]][::-1]


def encoder_input(tok, history, context_pieces, separator="none", gap=8, scaling="shared"):
    """Token IDs and mask for: context pieces (+ separator) + own history + end token.

    separator: "none" (pieces joined directly), "gap" (gap missing values after each piece, masked),
    "eos" (an end token after each piece). The context is cut from the front to fit MAX_INPUT.
    scaling: "shared" (every piece binned with the scale of the own history, the default) or "per-piece"
    (each context piece binned with its own scale, as Chronos does for a single series). The own history
    and the future always use the own history's scale.
    Returns ids, mask, the scale, the number of context values kept, and the share of them clipped.
    """
    scale = own_scale(history)
    eos, pad = tok.config.eos_token_id, tok.config.pad_token_id
    ctx_ids, ctx_mask = [], []
    for piece in context_pieces:
        ids, mask = bin_values(tok, piece, scale if scaling == "shared" else own_scale(piece))
        ctx_ids.append(ids)
        ctx_mask.append(mask)
        if separator == "gap":
            ctx_ids.append(np.full(gap, pad))
            ctx_mask.append(np.zeros(gap, dtype=bool))
        elif separator == "eos":
            ctx_ids.append(np.array([eos]))
            ctx_mask.append(np.ones(1, dtype=bool))
    ctx_ids = np.concatenate(ctx_ids) if ctx_ids else np.zeros(0, dtype=np.int64)
    ctx_mask = np.concatenate(ctx_mask) if ctx_mask else np.zeros(0, dtype=bool)
    room = MAX_INPUT - len(history)
    ctx_ids, ctx_mask = ctx_ids[max(0, len(ctx_ids) - room):], ctx_mask[max(0, len(ctx_mask) - room):]

    own_ids, own_mask = bin_values(tok, history, scale)
    ids = np.concatenate([ctx_ids, own_ids, [eos]]).astype(np.int64)
    mask = np.concatenate([ctx_mask, own_mask, [True]])

    last_bin = tok.config.n_tokens - 1
    real = ctx_mask & (ctx_ids != eos)
    clipped = float(np.mean((ctx_ids[real] == last_bin) | (ctx_ids[real] == tok.config.n_special_tokens + 1))) \
        if real.any() else 0.0
    return ids, mask, scale, int(real.sum()), clipped


def future_labels(tok, future, scale):
    ids, _ = bin_values(tok, future, scale)
    return ids.astype(np.int64)


def build_pairs(tok, targets, conditions, runs, separator="none", indices=None, scaling="shared"):
    """Every encoder input to score for one dataset, plus a row describing each.

    Each target once without context (run -1, mode "none"), then for each run and each condition:
    ("values", n) = n values of context, ("examples", k) = k whole windows. Contexts come from the
    other targets, in the order context_order(len(targets), i, run), the same function as on text.
    """
    rows, pairs = [], []
    for i in (range(len(targets)) if indices is None else indices):
        history, future = targets.history[i], targets.future[i]
        conditions_i = [("none", 0, None)]
        for run in range(runs):
            order = context_order(len(targets), i, run)
            for mode, size in conditions:
                pieces = values_context(targets, order, size) if mode == "values" else examples_context(targets, order, size)
                conditions_i.append((mode, size, (run, pieces)))
        for mode, size, extra in conditions_i:
            run, pieces = (-1, []) if extra is None else extra
            ids, mask, scale, n_ctx, clipped = encoder_input(tok, history, pieces, separator, scaling=scaling)
            rows.append(dict(target=i, run=run, mode=mode, size=size, context_values=n_ctx, clipped=clipped))
            pairs.append(dict(ids=ids, mask=mask, labels=future_labels(tok, future, scale)))
    return rows, pairs


# ---------------------------------------------------------------- the model pass

@torch.no_grad()
def future_logprobs(model, pairs, batch_size=32):
    """Log-prob of each true future token, one float32 array per pair (in input order).

    Inputs are left-padded (padding masked), labels right-padded with -100 (ignored; the decoder is
    causal, so a future step never depends on later steps or on padding after it).
    """
    device = model.device
    by_length = sorted(range(len(pairs)), key=lambda i: -len(pairs[i]["ids"]))
    results = [None] * len(pairs)
    for b in range(0, len(by_length), batch_size):
        batch = by_length[b: b + batch_size]
        width = max(len(pairs[i]["ids"]) for i in batch)
        k_max = max(len(pairs[i]["labels"]) for i in batch)
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        mask = torch.zeros(len(batch), width, dtype=torch.bool)
        labels = torch.full((len(batch), k_max), -100, dtype=torch.long)
        for row, i in enumerate(batch):
            p = pairs[i]
            ids[row, width - len(p["ids"]):] = torch.from_numpy(p["ids"])
            mask[row, width - len(p["mask"]):] = torch.from_numpy(p["mask"])
            labels[row, :len(p["labels"])] = torch.from_numpy(p["labels"])
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        picked = logp.gather(-1, labels.clamp(min=0).to(device)[..., None])[..., 0].cpu().numpy()
        for row, i in enumerate(batch):
            results[i] = picked[row, :len(pairs[i]["labels"])].astype(np.float32)
    return results
