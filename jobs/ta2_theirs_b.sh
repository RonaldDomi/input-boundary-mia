# TA2, part B: TSFMAudit's released probe for TimesFM-2.0 (full fine-tuning of the 500M model; see jobs/ta2_theirs.sh).
# Est. 7-9 h (smoke: ~200 s per dataset). Not resumable: resubmit from scratch.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 14:00 jobs/ta2_theirs_b.sh
set -eu
export TA2_PROBES="timesfm"
bash jobs/ta2_theirs.sh
