"""Data loaders for the paper's ablation datasets (App. B.3, used by Fig. 6 and Fig. 9).

Five datasets Pythia was trained on (the Pile, via MIMIR) and four published after
the Pile (2020). The paper's fifth unseen dataset, a Ukraine-updates web page, is
left out: it changes daily, so it can't be rebuilt. For Global News and Amazon
Reviews the paper doesn't say which part it used; the choices here are ours.

    from data import DATASETS, load
    texts = load("gsm8k")          # list of strings, the full pool, in source order

Each loader returns every usable text; choosing 1000 targets and cutting them to
512 tokens happens in codec.py, because it needs the tokenizer.
"""

import json
import re
import urllib.request
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

# name -> seen by Pythia (the Pile) or not
DATASETS = {
    "hackernews": True,
    "wikipedia": True,
    "github": True,
    "arxiv": True,
    "full_pile": True,
    "colonial_memories": False,
    "global_news": False,
    "gsm8k": False,
    "amazon_reviews": False,
}

MIMIR_FILES = {
    "hackernews": "cache_100_200_1000_512/train/hackernews_ngram_13_0.8.jsonl",
    "wikipedia": "cache_100_200_1000_512/train/wikipedia_(en)_ngram_13_0.8.jsonl",
    "github": "cache_100_200_1000_512/train/github_ngram_13_0.8.jsonl",
    "arxiv": "cache_100_200_1000_512/train/arxiv_ngram_13_0.8.jsonl",
    "full_pile": "cache_100_200_10000_512/train/full_pile.jsonl",
}

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/75806/pg75806.txt"   # Colonial Memories
CHUNK_CHARS = 600         # App. B: continuous text is split into 600-character chunks
AMAZON_FROM_MS = 1609459200000   # 2021-01-01 00:00 UTC, in milliseconds (the file's timestamp unit)


def download(name):
    """Local path of the file behind a dataset (downloaded on first use). Also what RunRecord.add_data records."""
    if name in MIMIR_FILES:   # gated: needs `hf auth login` and accepted terms
        return hf_hub_download("iamgroot42/mimir", MIMIR_FILES[name], repo_type="dataset")
    if name == "colonial_memories":
        path = DATA_DIR / "pg75806.txt"
        if not path.exists():
            DATA_DIR.mkdir(exist_ok=True)
            urllib.request.urlretrieve(GUTENBERG_URL, path)
        return str(path)
    if name == "global_news":
        return hf_hub_download("NickyNicky/global-news-dataset", "data/train-00000-of-00001.parquet", repo_type="dataset")
    if name == "gsm8k":
        return hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    if name == "amazon_reviews":
        # the paper doesn't name the category; Subscription_Boxes is the smallest file
        return hf_hub_download("McAuley-Lab/Amazon-Reviews-2023", "raw/review_categories/Subscription_Boxes.jsonl",
                               repo_type="dataset")
    raise KeyError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")


def load(name):
    path = download(name)
    if name in MIMIR_FILES:
        # each line is one JSON string: the start of a Pile document (at most 200 words)
        return [json.loads(line) for line in open(path)]
    if name == "colonial_memories":
        return gutenberg_chunks(Path(path).read_text())
    if name == "global_news":
        # all articles are from 2023; full_content is the article text (empty for some)
        texts = pd.read_parquet(path, columns=["full_content"])["full_content"].dropna()
        return [t for t in texts if t.strip()]
    if name == "gsm8k":
        # only the question: App. A.3.2 scores the text without extra formatting
        return pd.read_parquet(path)["question"].tolist()
    if name == "amazon_reviews":
        # reviews written from 2021 on, after the Pile (the file also has older ones)
        reviews = [json.loads(line) for line in open(path)]
        return [r["text"] for r in reviews if r["timestamp"] >= AMAZON_FROM_MS and r["text"].strip()]
    raise KeyError(name)


def gutenberg_chunks(raw):
    # the book is between the "*** START OF" and "*** END OF" lines
    lines = raw.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("*** START OF")) + 1
    end = next(i for i, line in enumerate(lines) if line.startswith("*** END OF"))
    book = "\n".join(lines[start:end]).strip()
    # the file wraps lines at ~70 characters: join those, keep the blank lines between paragraphs
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", book)]
    text = "\n\n".join(p for p in paragraphs if p)
    # consecutive 600-character chunks; the short remainder at the end is dropped
    return [text[i:i + CHUNK_CHARS] for i in range(0, len(text) - CHUNK_CHARS + 1, CHUNK_CHARS)]
