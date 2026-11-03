# TA2 analysis (docs/tsfmaudit-plan.md §13.3-13.7): runs on the WORKSPACE CPU (128 cores), not through wrun.
# Uses their evaluator module unmodified (imported by src/ta2_harness.py) in their env_main. The self-check is the gate
# for reading any number; the other steps do not depend on its output, so they run in parallel with it.
#   cd ~/codec-ts && bash jobs/ta2_analysis_cpu.sh [selfcheck]     # 'selfcheck' also (re)starts the self-check
set -eu
PY=$HOME/tsfmaudit_run/env_main/bin/python
CODE=$HOME/tsfmaudit_run/code
H="$PY src/ta2_harness.py"
C="--code_dir $CODE --candidates chronos tirex timesfm"
R=outputs/ta2_theirs
O=outputs/ta2_eval
L=data/ta2_logs
mkdir -p $O $L
S=outputs/ta2_eval_seedoff1_root
mkdir -p $S
for d in chronos_sft tirex_sft; do ln -sfn $PWD/outputs/ta2_theirs_seedoff1/$d $S/$d; done
for d in timesfm2p0_sft scratch_cnn_sft scratch_transformer_sft stat_sft visionts_sft; do ln -sfn $PWD/$R/$d $S/$d; done
run() { name=$1; shift; nohup "$@" > $L/$name.log 2>&1 & echo "$name: pid $!"; }
[ "${1:-}" = selfcheck ] && run selfcheck $H selfcheck $C --n_jobs 16 --results_root $R --real_root $R --out $O/selfcheck
run splits    $H splits $C --n_jobs 8  --results_root $R --labels L1 L2 L2_q1 L2_q0 --out $O/splits
run lpo       $H lpo    $C --n_jobs 40 --results_root $R --labels L1 L2 L2_q1 L2_q0 --variants allref_det allref noref --options primary --out $O/lpo
run lpo_sens  $H lpo    $C --n_jobs 24 --results_root $R --labels L1 L2 --variants allref_det --options uncapped cluster family --out $O/lpo_sens
run null      $H null   $C --n_jobs 24 --results_root $R --labels L2 L1 --variants allref_det --out $O/null
run seed_splits $H splits $C --n_jobs 4 --results_root $S --labels L1 L2 --out $O/seedoff1_splits
run seed_lpo  $H lpo    $C --n_jobs 8  --results_root $S --labels L1 L2 --variants allref_det allref --options primary --out $O/seedoff1_lpo
