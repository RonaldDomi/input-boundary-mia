# TA2, part A: TSFMAudit's released probes for Chronos-Bolt, TiRex and the four references (see jobs/ta2_theirs.sh).
# Est. 4-6 h (TiRex and VisionTS dominate; smoke: 45 s and 60 s per dataset). Not resumable: resubmit from scratch.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 10:00 jobs/ta2_theirs_a.sh
set -eu
export TA2_PROBES="chronos tirex scratch_cnn scratch_transformer stat visionts"
bash jobs/ta2_theirs.sh
