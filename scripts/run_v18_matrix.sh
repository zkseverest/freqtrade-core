#!/usr/bin/env bash
# v18 матрица: ablation новых групп (regime/deriv/volterm) + PCA + nogate.
# Фаза 1 — 6 обучений (ref,regime,deriv,volterm,allnew,pca, parallel=2).
# Фаза 2 — REUSE nogate (identifier v18_ref, вход без PPR-гейта) — после ref.
# Запуск: cd /root/freqtrade-ai && nohup bash scripts/run_v18_matrix.sh > runs/v18/_main.log 2>&1 &
set -uo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v18
TIMERANGE="20260101-20260501"
PARALLEL=2
mkdir -p "$RUNDIR"

run_one() {
  local name=$1
  local cfg="/freqtrade/user_data/configs/v18/config_v18_${name}_bt.json"
  local id="v18_${name}"; local log="$RUNDIR/${id}.log"; local t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] START $id"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" --strategy PPRFreqAI_1h_ATR_v18 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" --export trades --cache none > "$log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] DONE  $id ($(($(date +%s)-t0))s)" \
    || echo "[$(date +%H:%M:%S)] FAIL  $id (see $log)"
}
export -f run_one; export ROOT RUNDIR TIMERANGE

echo "=== v18 matrix start $(date) | timerange=$TIMERANGE ==="
echo "--- ФАЗА 1: обучение 6 моделей (parallel=$PARALLEL) ---"
TRAIN=(ref regime deriv volterm allnew pca)
printf "%s\n" "${TRAIN[@]}" | xargs -P $PARALLEL -n1 -I{} bash -c 'run_one "$@"' _ {}

echo "--- ФАЗА 2: reuse nogate (identifier v18_ref, вход без гейта) ---"
run_one nogate

echo "=== v18 matrix DONE $(date) ==="
echo "--- Reuse-проверка nogate (ожидаем Training_on_data=0) ---"
log="$RUNDIR/v18_nogate.log"
tr=$(grep -c "Training on data" "$log" 2>/dev/null); tr=${tr:-0}
fp=$(grep -ci "found.*backtesting prediction" "$log" 2>/dev/null); fp=${fp:-0}
echo "  v18_nogate: Training_on_data=$tr  found_prediction=$fp"
