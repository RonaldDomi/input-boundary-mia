# TA2 secondary replicate (plan §13.7): Chronos-Bolt and TiRex probes with every seed shifted by +1 (random head init
# and data order), to measure how much their released probe depends on one random head. Est. 2 h.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 5:00 jobs/ta2_seedrep.sh
set -eu
export TA2_PROBES="chronos tirex" TA2_SEED_OFFSET=1 TA2_OUT=$PWD/outputs/ta2_theirs_seedoff1
bash jobs/ta2_theirs.sh
