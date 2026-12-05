#!/usr/bin/env bash
# Расширение универсума: 4 модификации на 31 паре (журнал §16).
# Порядок: s4 (обучает tcf0nf_s4_p31) → d5 (обучает tcf0nf_d5_p31) → i90 (reuse d5) → noPPR ST@2.5R (reuse d5).
# Funding по всем 31 проверен (2024-09-20+). Последовательно (каждый прогон забирает все ядра, 8GB RAM).
set -u
ROOT=/root/freqtrade-ai
LOGDIR=$ROOT/runs/p31
TR=20250101-20260101
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"

# name : config : strategy
RUNS=(
  "s4_t05_off:config_s4_t05_off.json:PPRFreqAI_TC_F0nf"
  "d5_t05_off:config_d5_t05_off.json:PPRFreqAI_TC_F0nf"
  "d5_t05_i90:config_d5_t05_i90.json:PPRFreqAI_TC_F0nf"
  "noppr_st25_i90:config_noppr_st25_i90.json:MAPullbackFreqAI_1h"
)

for item in "${RUNS[@]}"; do
  IFS=":" read -r name cfg str <<< "$item"
  echo ">>> $name ($str) START $(date -u +%H:%M:%S)" | tee -a "$LOGDIR/run.log"
  T0=$(date +%s)
  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config user_data/configs/p31/$cfg --strategy $str \
    --freqaimodel XGBoostRegressorMultiTarget --timerange $TR \
    --export trades \
    > "$LOGDIR/$name.log" 2>&1
  T1=$(date +%s)
  RT=$(grep -c "Training model on" "$LOGDIR/$name.log")
  LATEST=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  RES=""
  if [ -n "$LATEST" ]; then cp "$LATEST" "$ROOT/backtest_results/p31_$name.zip"; RES="$ROOT/backtest_results/p31_$name.zip"; fi
  if [ -n "$RES" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name НЕТ РЕЗУЛЬТАТА"; fi
  echo "    $name DONE elapsed=$((T1-T0))s RT=$RT  $LINE" | tee -a "$LOGDIR/run.log"
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
echo "=== ИТОГ p31 ==="; grep "DONE elapsed" "$LOGDIR/run.log"

# S3-выгрузка новых моделей (Beget) — бэкап + защита от переполнения диска.
BUCKET=beget:1659b4b9af66-laudable-luchia
echo "=== S3 sync моделей p31 $(date -u +%H:%M:%S) ===" | tee -a "$LOGDIR/run.log"
for ident in tcf0nf_s4_p31 tcf0nf_d5_p31; do
  [ -d "$ROOT/models/$ident" ] && rclone sync "$ROOT/models/$ident" "$BUCKET/models/$ident" 2>&1 | tail -1
  echo "    S3: $ident → $BUCKET/models/$ident" | tee -a "$LOGDIR/run.log"
done
rclone copy "$ROOT/backtest_results" "$BUCKET/backups/vps2/backtest_results" --include "p31_*" 2>&1 | tail -1
echo "S3DONE: $(date -u)" >> "$LOGDIR/run.log"
df -h /root | tail -1 | awk "{print \"диск после: \"\$4\" свободно\"}" | tee -a "$LOGDIR/run.log"
