"""Run records: one JSON file per job run, saved next to the job's outputs.

Months later, a run record answers "where did this result come from?":
which code version, which settings, which software and hardware, which data
versions, and whether the run finished.

Usage inside a job script:

    from run_record import RunRecord

    with RunRecord("outputs/fig9/pythia-1.4b", config) as record:
        path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
        record.add_data("gsm8k_test", path)
        ...  # the actual work

The file is written when the run starts (status "running") and updated when it
ends ("completed" or "failed", with the error). A job that is resumed runs again,
so every run gets its own file: run-<UTC start time>.json.
"""

import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["torch", "transformers", "numpy", "pandas", "pyarrow", "huggingface-hub"]
ENV_PREFIXES = ("WURM", "WRUN", "SLURM", "CUDA_VISIBLE_DEVICES")
SECRET_WORDS = ("TOKEN", "SECRET", "KEY", "PASSWORD")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def code_version():
    # outputs/ is in git too, but results waiting to be committed are not code changes
    changed = _git("status", "--porcelain", "--", ".", ":(exclude)outputs")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": bool(changed),
        "changed_files": changed.splitlines() if changed else [],
    }


def software():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    lock = REPO_ROOT / "uv.lock"
    return {
        "python": sys.version.split()[0],
        "packages": versions,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
    }


def hardware():
    info = {"hostname": socket.gethostname(), "user": getpass.getuser(), "platform": platform.platform()}
    try:
        import torch

        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["cuda"] = torch.version.cuda
            driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True)
            info["driver"] = driver.stdout.strip().splitlines()[0] if driver.returncode == 0 and driver.stdout else None
        elif torch.backends.mps.is_available():
            info["device"] = "mps"
        else:
            info["device"] = "cpu"
    except ImportError:
        info["device"] = None
    return info


def job_environment():
    # scheduler variables only; never anything that looks like a secret
    return {k: v for k, v in os.environ.items()
            if k.startswith(ENV_PREFIXES) and not any(w in k.upper() for w in SECRET_WORDS)}


def hf_revision(path):
    # hf_hub_download paths look like .../snapshots/<revision>/<file>
    parts = Path(path).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None


class RunRecord:
    def __init__(self, out_dir, config):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        started = _now()
        self.path = self.out_dir / f"run-{started.replace(':', '').replace('+0000', 'Z')}.json"
        self._t0 = time.time()
        self.record = {
            "status": "running",
            "started_at": started,
            "ended_at": None,
            "duration_s": None,
            "script": sys.argv[0],
            "working_dir": os.getcwd(),
            "config": config,
            "code": code_version(),
            "software": software(),
            "hardware": hardware(),
            "job_environment": job_environment(),
            "data": {},
            "notes": {},
            "error": None,
        }

    def add_data(self, name, path):
        """Record a data file (or model) the run used, with its Hugging Face revision if it has one."""
        p = Path(path)
        self.record["data"][name] = {"path": str(p), "revision": hf_revision(p),
                                     "bytes": p.stat().st_size if p.is_file() else None}
        self.save()

    def note(self, key, value):
        """Anything else worth keeping, e.g. how many files were written or skipped."""
        self.record["notes"][key] = value
        self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.record, indent=2, default=str))
        tmp.replace(self.path)   # never leaves a half-written file behind

    def __enter__(self):
        self.save()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.record["ended_at"] = _now()
        self.record["duration_s"] = round(time.time() - self._t0, 1)
        if exc_type is None:
            self.record["status"] = "completed"
        else:
            self.record["status"] = "failed"
            self.record["error"] = "".join(traceback.format_exception(exc_type, exc, tb))[-4000:]
        self.save()
        return False   # never swallow the error: the job must still fail
