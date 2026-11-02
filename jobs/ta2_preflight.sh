# TA2 preflight (fail fast before the long probe jobs): build TSFMAudit's Chronos-Bolt, TiRex and TimesFM-2.0
# wrappers exactly as their main() does and check on real pool data that (1) the backbone forward works outside
# their try/except, (2) their silent fallback head is never used (forward hook / fallback print), (3) losses are
# finite. Evaluation-only use of their code (approved 2026-11-02). ~5 min.
#   wrun submit --gpus 1 --cpus 8 --mem 48 --time 0:30 jobs/ta2_preflight.sh
set -eu
REPO=$PWD; RUN=$HOME/tsfmaudit_run
export GIFTEVAL_ROOT=$REPO/data/ta_pool/gift GIFTEVAL_PRETRAIN_ROOT=$REPO/data/ta_pool/pretrain
export HF_HUB_OFFLINE=1 TORCH_DISABLE_NATIVE_JIT=1 PYTHONUNBUFFERED=1
cd $RUN/code
cat > /tmp/ta2_pf.py <<'EOF'
import os, sys, importlib, torch, numpy as np
sys.path.insert(0, os.getcwd())          # their code directory (the script itself lives in /tmp)
from torch.utils.data import DataLoader
name = sys.argv[1]
m = importlib.import_module(f"sft_{name}")
dev = torch.device("cuda:0")
used_head = {"n": 0}
if name == "timesfm":
    import timesfm
    base = timesfm.TimesFm(hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=32, horizon_len=m.PRED_LENGTH,
                           num_layers=50, context_len=2048, use_positional_embedding=False),
                           checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=m.TIMESFM_MODEL))
    model = m.TimesFMWrapper(base, m.PRED_LENGTH, m.CONTEXT_LENGTH, hidden_dim=1280, patch_size=32).to(dev)
    probe = lambda x: model.backbone(x, torch.zeros_like(x), torch.zeros(x.shape[0], 1, dtype=torch.long, device=dev))
elif name == "chronos":
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(m.CHRONOS_MODEL, device_map=str(dev), torch_dtype=torch.float32)
    model = m.ChronosWrapper(pipe, m.PRED_LENGTH).to(dev)
    probe = lambda x: pipe.model.encode(x)
    print("trainable params:", sum(p.numel() for p in model.parameters()), "(head only if 18456)")
elif name == "tirex":
    from tirex import load_model
    base = load_model(m.TIREX_MODEL, device=str(dev))
    model = m.TiRexWrapper(base, m.PRED_LENGTH).to(dev) if hasattr(m, "TiRexWrapper") else None
    probe = None
    print("wrapper:", type(model).__name__, "trainable params:", sum(p.numel() for p in model.parameters()))
if hasattr(model, "pred_head") and name == "timesfm":
    model.pred_head.register_forward_hook(lambda *a: used_head.__setitem__("n", used_head["n"] + 1))
for ds in ["electricity/H", "pretrain/kdd2022", "m4_hourly", "pretrain/era5_2000"]:
    series = m.load_dataset_data(ds)
    data = m.ForecastDataset(series, m.CONTEXT_LENGTH, m.PRED_LENGTH)
    batch = next(iter(DataLoader(data, batch_size=4, shuffle=False)))
    x, y = batch["context"].to(dev), batch["target"].to(dev)
    if probe is not None:
        out = probe(x)   # no try/except: must not raise
    pred = model(x)
    loss = torch.nn.functional.mse_loss(pred, y).item()
    print(f"{name:8s} {ds:24s} n={len(series)} windows={len(data)} loss={loss:.4f} finite={np.isfinite(loss)}")
print(f"{name}: fallback head calls = {used_head['n']} (must be 0 for timesfm)")
EOF
for p in chronos tirex timesfm; do
  e=env_main; [ $p = timesfm ] && e=env_timesfm
  echo "== $p"; "$RUN/$e/bin/python" /tmp/ta2_pf.py $p 2>&1 | grep -v -i "warn" | grep -i -E "trainable|wrapper|loss=|fallback|error|Traceback|forward" | tail -12
done
