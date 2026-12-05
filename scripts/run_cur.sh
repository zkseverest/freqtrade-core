#!/usr/bin/env bash
# Курированный универсум (журнал §17): 10 пар (PF>=1.5 из p31) + 5 пар TC = 15.
# 3 PPR-модификации: s4_t05_off, d5_t05_off, d5_t05_i90.
# 10 курированных reuse из tcf0nf_*_p31; 5 TC дообучаются под тем же identifier.
set -u
ROOT=/root/freqtrade-ai
LOGDIR=$ROOT/runs/cur
TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

for name in s4_t05_off d5_t05_off d5_t05_i90; do
  echo ">>> $name ($STR) START $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
  T0=$(date +%s)
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config user_data/configs/cur/config_$name.json --strategy $STR \
    --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
    --export trades \
    > "$LOGDIR/$name.log" 2>&1
  T1=$(date +%s)
  RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
  MERGE=$(grep -c MergeError "$LOGDIR/$name.log")
  LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  RES=""
  if [ -n "$LATEST" ] && [ "$MERGE" = "0" ]; then cp "$LATEST" "$ROOT/backtest_results/cur_$name.zip"; RES="$ROOT/backtest_results/cur_$name.zip"; fi
  if [ -n "$RES" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name НЕТ РЕЗУЛЬТАТА (Merge=$MERGE)"; fi
  echo "    $name DONE elapsed=$((T1-T0))s RT=$RT Merge=$MERGE  $LINE" | tee -a "$LOGDIR/run.log"
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ cur ==="; grep "DONE elapsed" "$LOGDIR/run.log"
