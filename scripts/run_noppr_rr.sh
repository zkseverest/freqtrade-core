#!/usr/bin/env bash
# RR-свип noPPR (журнал §15.1): 3 модели × 3 паттерна × RR{3,4} = 18 прогонов.
# Модели tcf0nf_s4/d5 reuse (RT=0); меняется только TP-барьер (entry_params.tp_atr).
set -u
ROOT=/root/freqtrade-ai
LOGDIR=$ROOT/runs/noppr_rr
TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf_noPPR
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

for m in s4 d5 i90; do
  for p in ma_pullback donchian pa_trend; do
    for rr in rr3 rr4; do
      name=${m}_${p}_${rr}
      echo ">>> $name ($STR) $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
      docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
        --config user_data/configs/noppr_rr/config_$name.json --strategy $STR \
        --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
        --export trades \
        > "$LOGDIR/$name.log" 2>&1
      RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
      LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
      RES=""
      if [ -n "$LATEST" ]; then cp "$LATEST" "$ROOT/backtest_results/noppr_$name.zip"; RES="$ROOT/backtest_results/noppr_$name.zip"; fi
      if [ -n "$RES" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name  НЕТ РЕЗУЛЬТАТА"; fi
      echo "    RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
    done
  done
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ RR ==="; grep "RT=" "$LOGDIR/run.log"
