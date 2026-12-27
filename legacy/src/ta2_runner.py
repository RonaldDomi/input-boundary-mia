"""Instrumented runner for TSFMAudit's released probes (docs/tsfmaudit-plan.md §13.2, §13.7).

Run from their code directory with their environment's Python:
    cd ~/tsfmaudit_run/code && ../env_main/bin/python ~/codec-ts/src/ta2_runner.py chronos

Imports their probe module `sft_<probe>` UNMODIFIED, attaches counters from the outside, then calls their own
`main()`. Nothing in their computation changes, except with TA2_SEED_OFFSET set (a secondary, disclosed replicate:
every `set_random_seed(s)` call becomes `set_random_seed(s + offset)`, which changes the random head's
initialization and the data order). Writes $OUTPUT_DIR/instrument/<probe>[_seedoffN].json with, per dataset:
  forward_calls     calls of their wrapper's forward (candidates)
  fallback_calls    TimesFM: calls of the fallback head (their silent except branch); Chronos/TiRex: their
                    "forward error" prints
  eval_calls, eval_windows, eval_scored   per call of evaluate_per_sample_loss: windows in the loader and windows
                    that got a finite loss (their silent drops show as scored < windows)
  ets_calls, ets_failures                 Stat: ExponentialSmoothing fits, and fits that raised (their fallback is
                    the naive last-value forecast)
This file contains none of their code.
"""

import collections
import importlib
import json
import os
import sys
from pathlib import Path

probe = sys.argv[1]
offset = int(os.environ.get("TA2_SEED_OFFSET", "0"))
sys.path.insert(0, os.getcwd())
m = importlib.import_module(f"sft_{probe}")

state = {"dataset": "<setup>"}
stats = collections.defaultdict(lambda: collections.defaultdict(int))


def count(key, n=1):
    stats[state["dataset"]][key] += n


# which dataset is being processed: their load_dataset_data is called once per dataset, before its probe
_load = m.load_dataset_data


def load_dataset_data(name, *args, **kwargs):
    state["dataset"] = name
    return _load(name, *args, **kwargs)


m.load_dataset_data = load_dataset_data

# silent drops in their per-sample evaluation
if hasattr(m, "evaluate_per_sample_loss"):
    _eval = m.evaluate_per_sample_loss

    def evaluate_per_sample_loss(model, data_loader, *args, **kwargs):
        out = _eval(model, data_loader, *args, **kwargs)
        count("eval_calls")
        count("eval_windows", len(data_loader.dataset))
        count("eval_scored", len(out))
        return out

    m.evaluate_per_sample_loss = evaluate_per_sample_loss

# forward calls and fallbacks of the candidate wrappers
import torch.nn as nn  # noqa: E402

for obj in list(vars(m).values()):
    if isinstance(obj, type) and issubclass(obj, nn.Module) and obj.__name__.endswith("Wrapper"):
        _fwd = obj.forward

        def forward(self, *args, _fwd=_fwd, **kwargs):
            count("forward_calls")
            return _fwd(self, *args, **kwargs)

        obj.forward = forward
        if probe == "timesfm":
            _init = obj.__init__

            def __init__(self, *args, _init=_init, **kwargs):
                _init(self, *args, **kwargs)
                # the fallback branch is the only path through pred_head in TimesFMWrapper.forward
                self.pred_head.register_forward_hook(lambda *a: count("fallback_calls"))

            obj.__init__ = __init__


def _print(*args, **kwargs):
    text = " ".join(str(a) for a in args)
    if "forward error" in text:
        count("fallback_calls")
    return print(*args, **kwargs)


m.print = _print     # their module-level print calls resolve to this name first

# Stat: ETS fits that raise (their code then forecasts the last value)
if probe == "stat":
    import statsmodels.tsa.holtwinters as hw
    _fit = hw.ExponentialSmoothing.fit

    def fit(self, *args, **kwargs):
        count("ets_calls")
        try:
            return _fit(self, *args, **kwargs)
        except Exception:
            count("ets_failures")
            raise

    hw.ExponentialSmoothing.fit = fit

# secondary replicate: shifted seeds (disclosed)
if offset:
    _seed = m.set_random_seed

    def set_random_seed(seed=42, *args, **kwargs):
        return _seed(seed + offset, *args, **kwargs)

    m.set_random_seed = set_random_seed

sys.argv = [f"sft_{probe}.py"]          # their scripts take no arguments (scratch_cnn defaults to --mode standard)
try:
    m.main()
finally:
    out = Path(os.environ["OUTPUT_DIR"]) / "instrument"
    out.mkdir(parents=True, exist_ok=True)
    tag = probe + (f"_seedoff{offset}" if offset else "")
    (out / f"{tag}.json").write_text(json.dumps({k: dict(v) for k, v in stats.items()}, indent=1))
    print(f"[ta2_runner] wrote {out / (tag + '.json')}")
