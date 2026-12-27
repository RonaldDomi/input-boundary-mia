# NH2 E4 dose-response (docs/nohist-plan.md, NH2): the E4 checkpoints after 250, 1,000 and 4,000 steps (group A and
# group B), scored exactly like the 16,000-step test (S5, CoDeC's setup, same 16 datasets, targets and contexts).
# Est. 20-40 min. Output: outputs/nh2_e4_doses_s5. Resumable.
#   wrun submit --gpus 1 --cpus 8 --mem 64 --time 2:00 jobs/nh2_e4_doses_s5.sh
set -eu
export HF_HUB_OFFLINE=1
export TORCH_DISABLE_NATIVE_JIT=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # jobs do not inherit the workspace setting
CONFIG=jobs/nh2_e4_doses_s5.json uv run python src/measure_nohist.py
