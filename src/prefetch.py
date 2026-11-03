"""Download every dataset and model the jobs need into the workspace's caches.

Run on the workspace (it has network access), never inside a job:

    ws uv run python src/prefetch.py

Jobs then run offline (HF_HUB_OFFLINE=1) and read the same files: the job container
mounts the workspace volume, so ~/.cache/huggingface and data/ are identical there.
"""

from huggingface_hub import hf_hub_download, snapshot_download

from data import DATASETS, download, load
import ts_data

MODELS = ["EleutherAI/pythia-70m", "EleutherAI/pythia-410m", "EleutherAI/pythia-1.4b"] + \
         [f"amazon/chronos-t5-{size}" for size in ["tiny", "mini", "small", "base", "large"]] + \
         ["autogluon/chronos-2", "autogluon/chronos-2-small", "autogluon/chronos-2-synth",
          "google/timesfm-2.5-200m-pytorch"] + \
         ["amazon/chronos-bolt-base", "NX-AI/TiRex", "google/timesfm-2.0-500m-pytorch"] + \
         ["NX-AI/TiRex-1.1-gifteval"] + \
         [f"Salesforce/moirai-{v}-R-{s}" for v in ["1.0", "1.1"] for s in ["small", "base", "large"]] + \
         ["Datadog/Toto-2.0-2.5B", "Datadog/Toto-2.0-2.5B-FT", "NX-AI/TiRex-2-gifteval-pretrain", "NX-AI/TiRex-2-gifteval-zs",
          "NX-AI/TiRex-2-fevbench"]   # TSFMAudit comparison; twins; LOTSA corpus; Toto-2.0; TiRex-2
# files used outside the datasets: gsm8k train holds the Fig. 1 texts (the smoke test checks them)
EXTRA_FILES = [("openai/gsm8k", "main/train-00000-of-00001.parquet")]

if __name__ == "__main__":
    for name in DATASETS:
        path = download(name)
        print(f"{name:18s} {len(load(name)):6d} texts  {path}", flush=True)
    for name in ts_data.CATALOGUE:
        series, step = ts_data.load(name)
        print(f"{name:24s} {len(series):7d} series  {ts_data.download(name)}", flush=True)
    for repo, filename in EXTRA_FILES:
        print(f"{repo}/{filename}  {hf_hub_download(repo, filename, repo_type='dataset')}", flush=True)
    for model in MODELS:
        # only what from_pretrained reads: the safetensors weights, config and tokenizer
        path = snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.ckpt"]
                                 if model.startswith("NX-AI/TiRex") else ["*.json", "*.safetensors", "*.txt"])
        print(f"{model:28s} {path}", flush=True)
    print("done")
