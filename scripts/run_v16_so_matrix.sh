#!/usr/bin/env bash
# Матрица sharpe-only (таргет &-fwd_sharpe), 30 пар, период 20260101-20260501.
# save/tb/plot_FI off → диск не растёт. parallel=2.
# Запуск: cd /root/freqtrade-ai && nohup bash scripts/run_v16_so_matrix.sh > runs/v16/_so_main.log 2>&1 &
set -uo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v16
TIMERANGE="20260101-20260501"
PARALLEL=2
mkdir -p "$RUNDIR"
CONFIGS=(
  so30_g3sm_t03
  so30_g3sm_t05
  so30_g3sm_t07
  so30_g3sm_es100_t05
  so30_g3_t05
  so30_smonly_t05
)
run_one() {
  local name=$1
  local cfg="/freqtrade/user_data/configs/v16/config_v16_${name}_bt.json"
  local id="v16_${name}"; local log="$RUNDIR/${id}.log"; local t0=$(date +%s)
  echo "[$(date +%H:%M:%S)] START $id"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" --strategy PPRFreqAI_1h_ATR_v16 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" --export trades --cache none > "$log" 2>&1 \
    && echo "[$(date +%H:%M:%S)] DONE  $id ($(($(date +%s)-t0))s)" \
    || echo "[$(date +%H:%M:%S)] FAIL  $id (see $log)"
}
export -f run_one; export ROOT RUNDIR TIMERANGE
echo "=== v16 sharpe-only matrix start $(date) | timerange=$TIMERANGE | ${#CONFIGS[@]} ранов ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n1 -I{} bash -c 'run_one "$@"' _ {}
echo "=== v16 sharpe-only matrix DONE $(date) ==="
