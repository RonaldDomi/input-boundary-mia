#!/usr/bin/env bash
# Host-side strict 4-GPU cap queue dispatcher (runs on coder.rodomi CPU, uses ZERO GPUs).
# Never lets rodomi's (running + pending) wrun GPU count exceed MAX_GPUS=4, leaving >=3 GPUs free for labmates!
# Usage (from ~/codec-ts on coder.rodomi):
#   nohup bash scripts/gpu4_dispatcher.sh > outputs/dispatcher.log 2>&1 &
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd /home/coder/codec-ts

MAX_GPUS=4
# Ordered Dec-23 bug-fix + final verification queue: "TIME|SCRIPT"
QUEUE=(
  "0:45|jobs/fix_released_and_blindspots.sh"
  "1:00|jobs/fix_mech_and_align.sh"
  "1:30|jobs/fix_text_and_vitcls.sh"
  "1:30|jobs/wave_c_binned.sh"
  "3:30|jobs/fix_combined_recipe.sh"
  "6:00|jobs/fix_scaling_laws.sh"
)

count_active() {
  wrun status --me 2>/dev/null | awk '$4=="running" || $4=="pending" {s+=$3} END {print s+0}'
}

echo "[$(date -u +%FT%TZ)] gpu4_dispatcher started (MAX_GPUS=$MAX_GPUS, ${#QUEUE[@]} queued jobs)"

for item in "${QUEUE[@]}"; do
  TIME_LIM="${item%%|*}"
  SCRIPT="${item#*|}"
  while true; do
    ACTIVE=$(count_active)
    if [ "$ACTIVE" -lt "$MAX_GPUS" ]; then
      echo "[$(date -u +%FT%TZ)] active=$ACTIVE < $MAX_GPUS -> submitting $SCRIPT (--time $TIME_LIM)"
      OUT=$(wrun submit --gpus 1 --cpus 8 --mem 96 --time "$TIME_LIM" "$SCRIPT" 2>&1)
      echo "[$(date -u +%FT%TZ)] $OUT"
      sleep 5
      break
    fi
    echo "[$(date -u +%FT%TZ)] active=$ACTIVE >= $MAX_GPUS -> waiting 60s before submitting $SCRIPT"
    sleep 60
  done
done

echo "[$(date -u +%FT%TZ)] All 6 fix jobs submitted cleanly. Dispatcher exiting."
