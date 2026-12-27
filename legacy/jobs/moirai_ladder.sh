# Moirai-1.1-R-base (91M, Salesforce, masked encoder, patch-32, exact mixture NLL, 3 seeds).
# Runs in envs/uni2ts. Est. ~20 min on 1 GPU. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 96 --time 1:00 jobs/moirai_ladder.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
CONFIG=jobs/ladder_moirai.json envs/uni2ts/.venv/bin/python src/run_framing_moirai.py
