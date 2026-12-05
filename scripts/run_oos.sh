#!/usr/bin/env bash
# OOS H1-2026: 3 PPR-мод на 15 курированных парах, период 2026-01-01..2026-06-15 (walk-forward, новые identifier).
set -u
ROOT=/root/freqtrade-ai; LOGDIR=$ROOT/runs/oos; TR=20260101-20260615; STR=PPRFreqAI_TC_F0nf
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"
for name in s4_t05_off d5_t05_off d5_t05_i90; do
  echo ">>> $name START $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"; T0=$(date +%s)
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config user_data/configs/oos/config_$name.json --strategy $STR \
    --freqaimodel XGBoostRegressorMultiTarget --timerange $TR --export trades \
    > "$LOGDIR/$name.log" 2>&1
  T1=$(date +%s); RT=$(grep -c "Training model on" "$LOGDIR/$name.log"); MERGE=$(grep -c MergeError "$LOGDIR/$name.log")
  LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  if [ -n "$LATEST" ] && [ "$MERGE" = "0" ]; then cp "$LATEST" "$ROOT/backtest_results/oos_$name.zip"; LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$ROOT/backtest_results/oos_$name.zip" "$name" 2>/dev/null); else LINE="$name FAIL Merge=$MERGE"; fi
  echo "    $name DONE elapsed=$((T1-T0))s RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
