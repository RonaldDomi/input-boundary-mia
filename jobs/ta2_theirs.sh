# TA2 (docs/tsfmaudit-plan.md, section 13): TSFMAudit's released probes, unmodified, on their pool (data/ta_pool in
# their directory layout): candidates Chronos-Bolt-base, TiRex, TimesFM-2.0; references ScratchCNN,
# ScratchTransformer, Stat (ETS), VisionTS. Their code and environments live OUTSIDE this repo
# (~/tsfmaudit_run/code = github.com/kkevin117/TSFMAudit @ 81d16dfa, no licence: run for evaluation only, with
# Ronald's approval of 2026-11-02; not committed, not redistributed). Envs: env_main (Py 3.12), env_timesfm
# (Py 3.11, timesfm 1.3.0), env_visionts (Py 3.11). Output: outputs/ta2_theirs/<probe>_sft/{summary,epoch_metrics}.csv,
# logs and a manifest (commits, GPU, package versions). Set TA2_POOL / TA2_OUT / TA2_PROBES to test or select.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 8:00 jobs/ta2_theirs.sh
set -eu
REPO=$PWD
RUN=$HOME/tsfmaudit_run
POOL=${TA2_POOL:-$REPO/data/ta_pool}
export OUTPUT_DIR=${TA2_OUT:-$REPO/outputs/ta2_theirs}
export GIFTEVAL_ROOT=$POOL/gift GIFTEVAL_PRETRAIN_ROOT=$POOL/pretrain
export CHECKPOINT_ROOT=$RUN/checkpoints VISIONTS_CKPT_DIR=$RUN/checkpoints/visionts
export HF_HUB_OFFLINE=1 TORCH_DISABLE_NATIVE_JIT=1 PYTHONUNBUFFERED=1
PROBES=${TA2_PROBES:-"chronos tirex scratch_cnn scratch_transformer stat timesfm visionts"}
mkdir -p "$OUTPUT_DIR/logs"
MANIFEST="$OUTPUT_DIR/run-$(date -u +%Y-%m-%dT%H%M%SZ).txt"
{ echo "tsfmaudit commit: $(git -C $RUN/code rev-parse HEAD)"; echo "codec-ts commit: $(git rev-parse HEAD)"
  echo "pool: $POOL"; echo "probes: $PROBES"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  echo "start: $(date -u)"; } > "$MANIFEST"
cd $RUN/code
env_of() { case $1 in timesfm) echo env_timesfm;; visionts) echo env_visionts;; *) echo env_main;; esac; }
for p in $PROBES; do
  t0=$(date +%s)
  "$RUN/$(env_of $p)/bin/python" "sft_$p.py" > "$OUTPUT_DIR/logs/$p.log" 2>&1 || echo "FAILED: $p" | tee -a "$MANIFEST"
  echo "$p: $(( $(date +%s) - t0 )) s, $(grep -ci 'error' $OUTPUT_DIR/logs/$p.log) lines mentioning 'error'" | tee -a "$MANIFEST"
done
for e in env_main env_timesfm env_visionts; do echo "== $e"; uv pip freeze --python "$RUN/$e/bin/python"; done >> "$MANIFEST"
echo "end: $(date -u)" >> "$MANIFEST"
