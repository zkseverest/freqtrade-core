#!/usr/bin/env bash
# v18mods: сначала smoke (2 пары, _smoke identifier), при успехе — полный reuse (identifier=v18_deriv).
# Запуск: cd /root/freqtrade-ai && nohup bash scripts/run_v18mods.sh > runs/v18mods/_main.log 2>&1 &
set -uo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v18mods
FULL_TR="20260101-20260501"
SMOKE_TR="20260101-20260120"
mkdir -p "$RUNDIR/smoke"

declare -A STRAT=(
  [v18_1_ema24]=PPRFreqAI_1h_ATR_v18_1 [v18_1_ema50]=PPRFreqAI_1h_ATR_v18_1
  [v18_1_ema200]=PPRFreqAI_1h_ATR_v18_1 [v18_2_retr50]=PPRFreqAI_1h_ATR_v18_2
)
NAMES=(v18_1_ema24 v18_1_ema50 v18_1_ema200 v18_2_retr50)

bt() {  # имя конфиг-суффикс strat timerange logfile
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$1" --strategy "$2" --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$3" --export trades --cache none > "$4" 2>&1
}

echo "=== SMOKE $(date) ==="
fail=0
for n in "${NAMES[@]}"; do
  printf "smoke %-14s ... " "$n"
  if bt "/freqtrade/user_data/configs/v18mods/config_${n}_smoke.json" "${STRAT[$n]}" "$SMOKE_TR" "$RUNDIR/smoke/${n}.log"; then
    if grep -qiE "Traceback|ValueError|KeyError|Exception" "$RUNDIR/smoke/${n}.log"; then
      echo "FAIL(лог)"; fail=1; grep -iE "Traceback|Error|Exception" "$RUNDIR/smoke/${n}.log" | head -2
    else echo "OK"; fi
  else echo "FAIL(exit)"; fail=1; tail -4 "$RUNDIR/smoke/${n}.log"; fi
done
rm -rf "$ROOT"/models/*_smoke 2>/dev/null
if [ "$fail" -ne 0 ]; then echo "❌ SMOKE FAIL — полный прогон отменён"; exit 1; fi
echo "✅ SMOKE OK"

echo "=== FULL (reuse v18_deriv) $(date) ==="
for n in "${NAMES[@]}"; do
  log="$RUNDIR/${n}.log"; t0=$(date +%s)
  printf "[%s] %-14s ... " "$(date +%H:%M:%S)" "$n"
  if bt "/freqtrade/user_data/configs/v18mods/config_${n}_bt.json" "${STRAT[$n]}" "$FULL_TR" "$log"; then
    tr=$(grep -c "Training on data" "$log"); tr=${tr:-0}
    echo "DONE ($(($(date +%s)-t0))s, Training=$tr)"
  else echo "FAIL (см $log)"; fi
done
echo "=== v18mods DONE $(date) ==="
