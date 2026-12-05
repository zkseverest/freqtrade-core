#!/usr/bin/env bash
# ST-выход на ma_pullback (журнал §15.2): 3 модели, use_supertrend=true, Phase-1 триггер 2R, ST 10/1.0.
# Модели reuse (RT=0); ST — НЕ фича (без %-) → модель не меняется.
set -u
ROOT=/root/freqtrade-ai
LOGDIR=$ROOT/runs/noppr_st
TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf_noPPR
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

for m in s4 d5 i90; do
  name=${m}_ma_pullback_st
  echo ">>> $name ($STR) $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config user_data/configs/noppr_st/config_$name.json --strategy $STR \
    --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
    --export trades \
    > "$LOGDIR/$name.log" 2>&1
  RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
  LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  RES=""
  if [ -n "$LATEST" ]; then cp "$LATEST" "$ROOT/backtest_results/noppr_$name.zip"; RES="$ROOT/backtest_results/noppr_$name.zip"; fi
  if [ -n "$RES" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name НЕТ РЕЗУЛЬТАТА"; fi
  # разбивка причин выхода (Фаза 2 / supertrend_exit / tp / time)
  EXITS=$(grep -oE "(tp_long|tp_short|supertrend_exit|time_exit|stop_loss|trailing_stop_loss)" "$LOGDIR/$name.log" | sort | uniq -c | tr '\n' ' ')
  echo "    RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ ST ==="; grep "RT=" "$LOGDIR/run.log"
