#!/usr/bin/env bash
# Эксперимент noPPR (журнал §15): не-PPR вход поверх обученных моделей F0nf (reuse, RT=0).
# 3 модели (s4_t05_off, d5_t05_off, d5_t05_i90) × 3 паттерна (ma_pullback/donchian/pa_trend) = 9.
# Стратегия PPRFreqAI_TC_F0nf_noPPR наследует фичи/таргеты F0nf → модели tcf0nf_s4/d5 переиспользуются.
set -u
ROOT=/root/freqtrade-ai
CFGDIR=$ROOT/configs/noppr
LOGDIR=$ROOT/runs/noppr
TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf_noPPR
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

for m in s4 d5 i90; do
  for p in ma_pullback donchian pa_trend; do
    name=${m}_${p}
    echo ">>> $name ($STR) $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
    docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
      --config user_data/configs/noppr/config_$name.json --strategy $STR \
      --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
      --export trades \
      > "$LOGDIR/$name.log" 2>&1
    RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
    # --export-filename игнорируется (deprecated) → берём свежий backtest-result-*.zip и фиксируем имя.
    LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
    RES=""
    if [ -n "$LATEST" ]; then
      cp "$LATEST" "$ROOT/backtest_results/noppr_$name.zip"
      RES="$ROOT/backtest_results/noppr_$name.zip"
    fi
    if [ -n "$RES" ]; then
      LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null)
    else
      LINE="$name  НЕТ РЕЗУЛЬТАТА (см. лог)"
    fi
    echo "    RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
  done
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ ===" ; grep "RT=" "$LOGDIR/run.log"
