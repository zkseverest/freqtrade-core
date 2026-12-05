#!/usr/bin/env bash
# Тест порогов входа для v14_g3_n24_es30 (v11b) и v15_g3_n24_es30 (v9).
# Использует --cache day — NO переобучения, только cached predictions.
# 18 ранов, параллельность 6 (быстро, каждый ран ~30 секунд без обучения).

set -euo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/thr_test
TIMERANGE="20260101-20260501"
PARALLEL=6

mkdir -p "$RUNDIR"

# Все 18 конфигов
CONFIGS=(
  v14es30_05 v14es30_052 v14es30_055 v14es30_057 v14es30_058
  v14es30_06 v14es30_062 v14es30_065 v14es30_07
  v15es30_05 v15es30_052 v15es30_055 v15es30_057 v15es30_058
  v15es30_06 v15es30_062 v15es30_065 v15es30_07
)

run_one() {
  local name=$1
  local cfg="/freqtrade/user_data/configs/thr_test/config_thr_${name}_bt.json"
  local log="$RUNDIR/thr_${name}.log"
  local t0=$(date +%s)

  echo "[$(date +%H:%M:%S)] START thr_${name}"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" \
    --strategy PPRFreqAI_1h_ATR_ThrTest \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" \
    --cache day \
    --export trades \
    > "$log" 2>&1 || { echo "[$(date +%H:%M:%S)] FAIL thr_${name}"; return 1; }
  echo "[$(date +%H:%M:%S)] DONE  thr_${name} ($(($(date +%s)-t0))s)"
}
export -f run_one
export ROOT RUNDIR TIMERANGE

echo "=== Threshold sweep: ${#CONFIGS[@]} runs, parallel=$PARALLEL, --cache day ==="
echo "=== NO retraining — using cached predictions ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n 1 -I {} bash -c 'run_one "$@"' _ {}
echo "=== DONE at $(date) ==="
