"""Pre-fetch all Hugging Face datasets and model weights required by the active paper experiments.

Run once on a machine with network access before running offline GPU jobs (HF_HUB_OFFLINE=1):

    uv run python src/prefetch.py
    uv run python src/fetch_data.py    # builds the 2026 unseen series in data/extra/*.parquet
"""

from huggingface_hub import hf_hub_download, snapshot_download

from data import DATASETS, download, load
import ts_data

MODELS = (
    # Time-series foundation models (Chronos-T5, Chronos-Bolt, Chronos-3, Chronos-2-Synth, TimesFM-2.0, Moirai-1.1)
    [f"amazon/chronos-t5-{s}" for s in ("tiny", "mini", "small", "base", "large")]
    + ["amazon/chronos-bolt-small", "amazon/chronos-bolt-base"]
    + [f"amazon/chronos-3-{s}" for s in ("tiny", "mini", "small", "base", "large")]
    + ["autogluon/chronos-2-synth"]
    + ["google/timesfm-2.0-500m-pytorch"]
    + [f"Salesforce/moirai-1.1-R-{s}" for s in ("small", "base", "large")]
    # Text LLM controls
    + ["EleutherAI/pythia-160m", "EleutherAI/pythia-410m", "Qwen/Qwen2.5-0.5B"]
    # Cross-modal vision & audio models
    + ["facebook/vit-mae-base", "google/vit-base-patch16-224", "MIT/ast-finetuned-audioset-10-10-0.4593"]
)

EXTRA_DATASET_FILES = [
    ("openai/gsm8k", "main/train-00000-of-00001.parquet"),
    ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
    ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet"),
    ("Salesforce/wikitext", "wikitext-103-raw-v1/train-00001-of-00002.parquet"),
    ("McAuley-Lab/Amazon-Reviews-2023", "raw/review_categories/Digital_Music.jsonl"),
    ("ethz/food101", "data/validation-00000-of-00003.parquet"),
]


if __name__ == "__main__":
    for name in ("global_news", "amazon_reviews"):
        if name in DATASETS:
            path = download(name)
            print(f"{name:22s} {len(load(name)):6d} texts  {path}", flush=True)
    for name in ts_data.CATALOGUE:
        series, _ = ts_data.load(name)
        print(f"{name:24s} {len(series):7d} series  {ts_data.download(name)}", flush=True)
    for repo, filename in EXTRA_DATASET_FILES:
        print(f"{repo}/{filename}  {hf_hub_download(repo, filename, repo_type='dataset')}", flush=True)
    for model in MODELS:
        path = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.bin"])
        print(f"{model:42s} {path}", flush=True)
    print("done")
