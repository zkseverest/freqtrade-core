#!/usr/bin/env bash
# v13 matrix runner — параллельный запуск 11 бэктестов на VPS-2.
#
# Логика:
#   1. Для каждого конфига запускает `docker compose run --rm freqtrade-freqai backtesting`
#   2. После завершения копирует модель в S3 (rclone)
#   3. Удаляет тяжёлые файлы модели локально, оставляя metadata + tensorboard
#   4. Параллельность: xargs -P 4 (4 одновременных бэктеста)
#
# Запуск на VPS-2:
#   cd /root/freqtrade-ai
#   bash scripts/run_v13_matrix.sh
#
# TensorBoard: http://212.8.229.89:6006

set -euo pipefail

ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v13
S3_PREFIX="beget:1659b4b9af66-laudable-luchia/models/v13"
TIMERANGE="20260101-20260501"
PARALLEL=4

mkdir -p "$RUNDIR"

CONFIGS=(
  baseline_v9filt
  g0_n12 g0_n24
  g1_n12 g1_n24
  g2_n12 g2_n24
  g3_n12 g3_n24
  g4_n12 g4_n24
)

run_one() {
  local name=$1
  local cfg_path="/freqtrade/user_data/configs/v13/config_v13_${name}_bt.json"
  local id="v13_${name}"
  [[ "$name" == "baseline_v9filt" ]] && id="v13_baseline_v9filt"
  local log="$RUNDIR/${id}.log"
  local started=$(date +%s)

  echo "[$(date +%H:%M:%S)] START $id"

  # Выбор стратегии: baseline = старая PPRFreqAI_1h_ATR, остальные = v13
  local strategy="PPRFreqAI_1h_ATR_v13"
  [[ "$name" == "baseline_v9filt" ]] && strategy="PPRFreqAI_1h_ATR"

  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg_path" \
    --strategy "$strategy" \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" \
    --export trades \
    --cache none \
    > "$log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] FAIL $id (see $log)"
      return 1
    }

  local elapsed=$(( $(date +%s) - started ))
  echo "[$(date +%H:%M:%S)] DONE  $id (${elapsed}s)"

  # Копия моделей в S3
  if [[ -d "$ROOT/models/$id" ]]; then
    rclone copy "$ROOT/models/$id/" "$S3_PREFIX/$id/" \
      --transfers 8 --checkers 16 --quiet || \
      echo "[$(date +%H:%M:%S)] WARN rclone failed for $id"

    # Очистка: удалить большие model.json + data_dictionary, оставить metadata + tensorboard + FI плоты
    find "$ROOT/models/$id" -type f \
      \( -name "*model*.json" -o -name "*data_dictionary*" -o -name "*svm_model*" \) \
      -size +1M -delete 2>/dev/null || true
  fi
}
export -f run_one
export ROOT RUNDIR S3_PREFIX TIMERANGE

# Параллельный запуск волнами по PARALLEL
echo "=== v13 matrix start: ${#CONFIGS[@]} jobs, parallel=$PARALLEL ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n 1 -I {} bash -c 'run_one "$@"' _ {}

echo "=== v13 matrix DONE at $(date) ==="
echo "Logs: $RUNDIR/"
echo "TensorBoard: http://212.8.229.89:6006"
echo "S3 models: $S3_PREFIX/"
