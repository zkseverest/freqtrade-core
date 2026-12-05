#!/usr/bin/env bash
# v16 A/B: single_g3_30p seed=42 (baseline thr0.6) vs es100+thr0.5. Период 17 мес.
# save_backtest_models=false → диск не растёт. parallel=2.
set -uo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v16
TIMERANGE="20250101-20260601"
mkdir -p "$RUNDIR"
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
echo "=== v16 A/B start $(date) | timerange=$TIMERANGE ==="
printf "%s\n" sg3_30p_seed sg3_30p_es100_thr05 | xargs -P 2 -n1 -I{} bash -c 'run_one "$@"' _ {}
echo "=== v16 A/B DONE $(date) ==="
