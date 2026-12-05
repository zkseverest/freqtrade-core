#!/usr/bin/env bash
# v17 sharpe-only matrix: 7 ранов / 5 ОБУЧЕНИЙ. Период 20260101-20260501, плечо 10, wallet=5000.
# Фаза 1 — обучение 5 моделей (A,B,C,D,E, parallel=2).
# Фаза 2 — REUSE предсказаний модели A (identifier v17_modelA_n24_tr120) с порогами 0.6/0.7.
#          Строго ПОСЛЕ фазы 1: t06/t07 не обучают, а берут готовые feather-предсказания A.
# Запуск: cd /root/freqtrade-ai && nohup bash scripts/run_v17_matrix.sh > runs/v17/_main.log 2>&1 &
set -uo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v17
TIMERANGE="20260101-20260501"
PARALLEL=2
mkdir -p "$RUNDIR"

run_one() {
  local name=$1
  local cfg="/freqtrade/user_data/configs/v17/config_v17_${name}_bt.json"
  local id="v17_${name}"; local log="$RUNDIR/${id}.log"; local t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] START $id"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" --strategy PPRFreqAI_1h_ATR_v17 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" --export trades --cache none > "$log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] DONE  $id ($(($(date +%s)-t0))s)" \
    || echo "[$(date +%H:%M:%S)] FAIL  $id (see $log)"
}
export -f run_one; export ROOT RUNDIR TIMERANGE

echo "=== v17 matrix start $(date) | timerange=$TIMERANGE ==="

# --- ФАЗА 1: обучение 5 моделей (A,B,C,D,E) ---
echo "--- ФАЗА 1: обучение 5 моделей (parallel=$PARALLEL) ---"
TRAIN=(lev10_t05 lev10_n12 lev10_tr60 lev10_nospw lev10_es)
printf "%s\n" "${TRAIN[@]}" | xargs -P $PARALLEL -n1 -I{} bash -c 'run_one "$@"' _ {}

# Гейт: модель A должна была обучиться, иначе reuse невозможен
if ! grep -q "DONE  v17_lev10_t05" "$RUNDIR/v17_lev10_t05.log" 2>/dev/null; then
  if grep -q "FAIL\|Traceback\|Error" "$RUNDIR/v17_lev10_t05.log" 2>/dev/null; then
    echo "ABORT: модель A (t05) не обучилась — reuse невозможен. См. $RUNDIR/v17_lev10_t05.log"
    exit 1
  fi
fi

# --- ФАЗА 2: reuse предсказаний модели A с порогами 0.6/0.7 ---
echo "--- ФАЗА 2: reuse модели A (пороги 0.6/0.7) ---"
REUSE=(lev10_t06 lev10_t07)
printf "%s\n" "${REUSE[@]}" | xargs -P $PARALLEL -n1 -I{} bash -c 'run_one "$@"' _ {}

echo "=== v17 matrix DONE $(date) ==="

# --- Reuse-проверка: в t06/t07 должно быть 'found prediction', НЕ 'Training on data' ---
echo "--- Reuse-проверка ---"
for r in lev10_t06 lev10_t07; do
  log="$RUNDIR/v17_${r}.log"
  tr=$(grep -c "Training on data" "$log" 2>/dev/null); tr=${tr:-0}
  fp=$(grep -ci "found.*backtesting prediction" "$log" 2>/dev/null); fp=${fp:-0}
  echo "  v17_${r}: Training_on_data=$tr  found_prediction=$fp  (ожидаем Training=0)"
done
