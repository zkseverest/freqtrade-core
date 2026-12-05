#!/usr/bin/env bash
# Версия 1 (§18): PPR-вход + RR2 ATR-барьер + Фаза 2 + выход по SuperTrend.
# Свип множителя ST 1/2/3 (период 10). 15 курированных пар. Модели reuse (tcf0nf_d5_p31, RT=0).
set -u
ROOT=/root/freqtrade-ai
LOGDIR=$ROOT/runs/pprst
TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf_noPPR
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

for m in 1 2 3; do
  name=ppr_st_m${m}
  echo ">>> $name ($STR) START $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config user_data/configs/pprst/config_$name.json --strategy $STR \
    --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
    --export trades \
    > "$LOGDIR/$name.log" 2>&1
  RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
  MERGE=$(grep -c MergeError "$LOGDIR/$name.log")
  LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  RES=""
  if [ -n "$LATEST" ] && [ "$MERGE" = "0" ]; then cp "$LATEST" "$ROOT/backtest_results/pprst_$name.zip"; RES="$ROOT/backtest_results/pprst_$name.zip"; fi
  if [ -n "$RES" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name НЕТ РЕЗУЛЬТАТА (Merge=$MERGE)"; fi
  echo "    $name DONE RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ pprst ==="; grep "DONE RT" "$LOGDIR/run.log"
