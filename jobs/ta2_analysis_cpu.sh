# TA2 analysis (docs/tsfmaudit-plan.md §13.3-13.7): runs on the WORKSPACE CPU (128 cores), not through wrun.
# Uses their evaluator module unmodified (imported by src/ta2_harness.py) in their env_main.
#   cd ~/codec-ts && nohup bash jobs/ta2_analysis_cpu.sh > data/ta2_analysis.log 2>&1 &
set -eu
PY=$HOME/tsfmaudit_run/env_main/bin/python
CODE=$HOME/tsfmaudit_run/code
H="$PY src/ta2_harness.py"
C="--code_dir $CODE --candidates chronos tirex timesfm --n_jobs 100"
R=outputs/ta2_theirs
O=outputs/ta2_eval
mkdir -p $O
echo "start $(date -u)"
# 1. self-check on the real outputs (their CLI vs harness, both label sets)
$H selfcheck $C --results_root $R --real_root $R --out $O/selfcheck
# 2. their 30 splits, all variants, cross-fitted tau, every label set
$H splits $C --results_root $R --labels L1 L2 L2_q1 L2_q0 --out $O/splits
# 3. leave-pair-out: primary for all variants and label sets; sensitivity options for the primary variant
$H lpo $C --results_root $R --labels L1 L2 L2_q1 L2_q0 --variants allref_det allref noref --options primary --out $O/lpo
$H lpo $C --results_root $R --labels L1 L2 --variants allref_det --options uncapped cluster family --out $O/lpo_sens
# 4. permutation null for the primary variant
$H null $C --results_root $R --labels L2 L1 --variants allref_det --out $O/null
# 5. seed replicate (Bolt, TiRex with seeds +1; references and TimesFM from the main run)
S=outputs/ta2_eval_seedoff1_root
mkdir -p $S
for d in chronos_sft tirex_sft; do ln -sfn $PWD/outputs/ta2_theirs_seedoff1/$d $S/$d; done
for d in timesfm2p0_sft scratch_cnn_sft scratch_transformer_sft stat_sft visionts_sft; do ln -sfn $PWD/$R/$d $S/$d; done
$H splits $C --results_root $S --labels L1 L2 --out $O/seedoff1_splits
$H lpo $C --results_root $S --labels L1 L2 --variants allref_det allref --options primary --out $O/seedoff1_lpo
echo "end $(date -u)"
