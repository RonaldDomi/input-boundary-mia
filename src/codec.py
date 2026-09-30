"""CoDeC (Zawalski et al., arXiv 2510.27055): contamination detection via in-context learning.

For each target text x of a dataset:
  1. baseline:   log-probs of x's tokens on their own
  2. in context: log-probs of the same tokens with other examples of the dataset in front
  3. delta:      mean in-context log-prob - mean baseline log-prob (skipping the start of x)
The dataset's score is the fraction of targets with delta < 0 ("context hurt").

Conventions (see CLAUDE.md, "Method conventions"):
  - Context, separator and target are tokenized separately and the ID lists joined.
  - Log-probs are stored for every target token from token 1 (token 0 has no
    prediction without context). The skip is applied only when computing deltas:
    stored index 0 = token 1, so skip=10 scores stored index 10.. = tokens 11..end.
  - float32 weights, log-softmax in float32.

    tokenizer, model = load_model("EleutherAI/pythia-70m")
    targets = select_targets(tokenizer, texts, n=100)
    prefix = example_context(targets, order=context_order(len(targets), i=0, run=0), k=1, sep_ids=...)
    logprobs = target_logprobs(model, [([], targets.ids[0]), (prefix, targets.ids[0])])
"""

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SKIP = 10           # predictions ignored at the start of the target (App. A.2)
MAX_TOKENS = 512    # targets, and each context example, are cut to this many tokens
MAX_LENGTH = 2048   # Pythia's context window: longer inputs are cut from the front of the context


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(name, device=None, dtype=torch.float32):
    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    return tokenizer, model


def tokenize(tokenizer, text):
    return tokenizer(text, add_special_tokens=False).input_ids


# ---------------------------------------------------------------- targets

@dataclass
class Targets:
    pool_index: list   # row of each target in the loader's list
    ids: list          # token IDs, cut to MAX_TOKENS
    texts: list        # the text those IDs decode to (the cut text), used for character contexts

    def __len__(self):
        return len(self.ids)


def select_targets(tokenizer, pool, n, seed=0, max_tokens=MAX_TOKENS, min_tokens=SKIP + 2):
    """A fixed random choice of n texts from the pool, each cut to max_tokens.

    Texts with fewer than min_tokens tokens are passed over: with skip=10, a target
    needs at least 12 tokens to have one scored token.
    """
    order = np.random.default_rng(seed).permutation(len(pool))
    pool_index, ids = [], []
    for j in order:
        tokens = tokenize(tokenizer, pool[j])[:max_tokens]
        if len(tokens) >= min_tokens:
            pool_index.append(int(j))
            ids.append(tokens)
        if len(ids) == n:
            break
    return Targets(pool_index, ids, [tokenizer.decode(t) for t in ids])


# ---------------------------------------------------------------- contexts

def context_order(n, i, run):
    """A random order of the other targets (the dataset without target i).

    Seeded by (run, i), so every context size uses the same order: k examples = the
    first k of it. The contexts are nested, and differences between sizes are not
    caused by drawing different examples.
    """
    order = np.random.default_rng([run, i]).permutation(n)
    return order[order != i]


def example_context(targets, order, k, sep_ids):
    """k whole examples: ex1 + sep + ex2 + sep + ... + exk + sep (token IDs, ready to put before the target)."""
    prefix = []
    for j in order[:k]:
        prefix += targets.ids[j] + sep_ids
    return prefix


def char_context(tokenizer, targets, order, n_chars, separator):
    """Exactly n_chars characters of context: examples joined by the separator, cut at n_chars.

    The last example is usually cut mid-text. The separator after the context is added
    as its own tokens, as with example contexts.
    """
    text, parts = "", []
    for j in order:
        parts.append(targets.texts[j])
        text = separator.join(parts)
        if len(text) >= n_chars:
            break
    return tokenize(tokenizer, text[:n_chars]) + tokenize(tokenizer, separator)


def fit_window(prefix, target_ids, max_length=MAX_LENGTH):
    """Cut the context from the front so context + target fit the model; keeps the part next to the target."""
    room = max_length - len(target_ids)
    if len(prefix) <= room:
        return prefix, False
    return prefix[len(prefix) - room:], True


def build_pairs(tokenizer, targets, conditions, runs, separator, indices=None):
    """Every (context, target) pair to score for one dataset, plus a row describing each.

    Each target once without context (run -1, mode "none": the baseline is the same in
    every run), then for each run and each condition (mode, size) with its context:
    mode "examples" = size whole examples, mode "chars" = size characters.

    indices: only these targets (default: all). Their contexts still come from all targets,
    so a job can score a dataset in parts and get the same pairs as in one go.
    """
    sep_ids = tokenize(tokenizer, separator)
    rows, pairs = [], []
    for i in (range(len(targets)) if indices is None else indices):
        target = targets.ids[i]
        rows.append(dict(target=i, run=-1, mode="none", size=0, truncated=False))
        pairs.append(([], target))
        for run in range(runs):
            order = context_order(len(targets), i, run)
            for mode, size in conditions:
                if mode == "examples":
                    prefix = example_context(targets, order, size, sep_ids)
                else:
                    prefix = char_context(tokenizer, targets, order, size, separator)
                prefix, truncated = fit_window(prefix, target)
                rows.append(dict(target=i, run=run, mode=mode, size=size, truncated=truncated))
                pairs.append((prefix, target))
    return rows, pairs


# ---------------------------------------------------------------- the model pass

@torch.no_grad()
def target_logprobs(model, pairs, batch_tokens=8192, head_chunk=2048):
    """Log-probs of the target tokens 1..end for each (prefix_ids, target_ids) pair.

    Returns one float32 array per pair, of length len(target_ids) - 1, in input order.
    An empty prefix gives the baseline.

    Pairs are sorted by length and packed into batches of at most batch_tokens padded
    tokens. Right padding needs no attention mask: the model is causal, so padding after
    a sequence never affects it. The output layer (hidden -> 50k-word vocabulary) is
    applied only at the positions that predict target tokens, head_chunk positions at
    a time, which keeps memory low.
    """
    device = model.device
    body, head = model.base_model, model.get_output_embeddings()
    lengths = [len(p) + len(t) for p, t in pairs]
    by_length = sorted(range(len(pairs)), key=lambda i: -lengths[i])
    results = [None] * len(pairs)

    start = 0
    while start < len(by_length):
        # the first sequence of a batch is its longest: take as many as fit
        width = lengths[by_length[start]]
        size = max(1, batch_tokens // width)
        batch = by_length[start:start + size]
        start += size

        ids = torch.zeros(len(batch), width, dtype=torch.long)
        for row, i in enumerate(batch):
            prefix, target = pairs[i]
            ids[row, :lengths[i]] = torch.tensor(prefix + target)
        ids = ids.to(device)
        hidden = body(input_ids=ids).last_hidden_state

        # position p predicts token p+1: target tokens 1..end are predicted at
        # positions len(prefix) .. len(prefix) + len(target) - 2
        rows, positions = [], []
        for row, i in enumerate(batch):
            prefix, target = pairs[i]
            pos = torch.arange(len(prefix), len(prefix) + len(target) - 1)
            rows.append(torch.full_like(pos, row))
            positions.append(pos)
        rows, positions = torch.cat(rows).to(device), torch.cat(positions).to(device)
        true_next = ids[rows, positions + 1]

        picked = []
        for c in range(0, len(rows), head_chunk):
            h = hidden[rows[c:c + head_chunk], positions[c:c + head_chunk]]
            logp = torch.log_softmax(head(h).float(), dim=-1)
            picked.append(logp.gather(1, true_next[c:c + head_chunk, None]).squeeze(1))
        picked = torch.cat(picked).cpu().numpy().astype(np.float32)

        offset = 0
        for i in batch:
            n = len(pairs[i][1]) - 1
            results[i] = picked[offset:offset + n]
            offset += n
    return results


# ---------------------------------------------------------------- scores

def delta(context_logprobs, baseline_logprobs, skip=SKIP):
    """Change in mean confidence on one target: positive = the context helped."""
    return float(np.mean(context_logprobs[skip:]) - np.mean(baseline_logprobs[skip:]))


def codec_score(deltas):
    """Fraction of targets whose confidence dropped with context (the paper's contamination score)."""
    return float(np.mean(np.asarray(deltas) < 0))
