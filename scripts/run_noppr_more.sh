#!/usr/bin/env bash
# Доп. прогоны §15.3: (1) s4/d5 t03+RR3 (больше сделок); (2) ST с Фазой 2 после 2.5R (s4/d5/i90).
set -u
ROOT=/root/freqtrade-ai
LOGDIR=$ROOT/runs/noppr_more
TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf_noPPR
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

for name in s4_t03_rr3 d5_t03_rr3 s4_st25 d5_st25 i90_st25; do
  echo ">>> $name ($STR) $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config user_data/configs/noppr_more/config_$name.json --strategy $STR \
    --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
    --export trades \
    > "$LOGDIR/$name.log" 2>&1
  RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
  LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  RES=""
  if [ -n "$LATEST" ]; then cp "$LATEST" "$ROOT/backtest_results/noppr_$name.zip"; RES="$ROOT/backtest_results/noppr_$name.zip"; fi
  if [ -n "$RES" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name НЕТ РЕЗУЛЬТАТА"; fi
  echo "    RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ ==="; grep "RT=" "$LOGDIR/run.log"
