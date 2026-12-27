# Smoke test for TA2: all 7 probes on a 2-dataset pool (electricity/H, kdd2022; links into data/ta_pool). ~15 min.
#   wrun submit --gpus 1 --cpus 8 --mem 32 --time 1:00 jobs/ta2_smoke.sh
set -eu
S=$PWD/data/ta_pool_smoke
mkdir -p $S/gift/electricity $S/pretrain
ln -sfn $PWD/data/ta_pool/gift/electricity/H $S/gift/electricity/H
ln -sfn $PWD/data/ta_pool/pretrain/kdd2022 $S/pretrain/kdd2022
TA2_POOL=$S TA2_OUT=$PWD/outputs/smoke_ta2 bash jobs/ta2_theirs.sh
