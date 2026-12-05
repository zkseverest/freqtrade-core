#!/usr/bin/env bash
# v15 matrix runner — 7 ранов, v9 одиночный таргет (исправленная архитектура).
# Параллельность: 3 × n_jobs=5 = 15 ядер + 1 overhead (VPS-2: 16 CPU / 16 GB).
# ETA: ~75 мин (3 волны × ~25 мин).
#
# ⚠️ Архитектура: PPRFreqAI_1h_ATR_v15 → PPRFreqAI_1h_ATR (v9, 807 строк)
#    Таргет: одиночный &-tp_long / &-tp_short (не _1/_2/_3 как в v11b/v14)
#
# Запуск: cd /root/freqtrade-ai && tmux new -s v15matrix 'bash scripts/run_v15_matrix.sh'
# TensorBoard: http://212.8.229.89:6006

set -euo pipefail

ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v15
S3="beget:1659b4b9af66-laudable-luchia/models/v15"
TIMERANGE="20260101-20260501"
PARALLEL=3

mkdir -p "$RUNDIR"

CONFIGS=(
  g3_n24_es30
  g3_n24_t120
  g3_n36
  g3_n36_t120
  g5_n24
  g7v2_n24
  g5g7v2_n36
)

run_one() {
  local name=$1
  local cfg="/freqtrade/user_data/configs/v15/config_v15_${name}_bt.json"
  local id="v15_${name}"
  local log="$RUNDIR/${id}.log"
  local t0=$(date +%s)

  echo "[$(date +%H:%M:%S)] START $id"

  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" \
    --strategy PPRFreqAI_1h_ATR_v15 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" \
    --export trades --cache none \
    > "$log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] FAIL $id (see $log)"
      return 1
    }

  echo "[$(date +%H:%M:%S)] DONE  $id ($(($(date +%s)-t0))s)"

  # Архив metadata (для per-pair FI анализа)
  if [[ -d "$ROOT/models/$id" ]]; then
    mkdir -p $RUNDIR/metadata_archive/$id
    find $ROOT/models/$id -name '*metadata.json' \
      -exec cp {} $RUNDIR/metadata_archive/$id/ \;

    # S3 sync (модели + tensorboard events)
    rclone copy $ROOT/models/$id/ $S3/$id/ \
      --transfers 8 --checkers 16 --quiet || \
      echo "WARN: rclone failed for $id"

    # Удалить только тяжёлые бинарники (tensorboard events оставить)
    find $ROOT/models/$id -type f \( \
      -name '*_model.joblib' \
      -o -name '*feature_pipeline.pkl' \
      -o -name '*label_pipeline.pkl' \
      -o -name '*trained_df.pkl' \
      -o -name '*trained_dates_df.pkl' \
    \) -delete 2>/dev/null || true

    echo "  S3 sync done, heavy files removed (tensorboard/metadata kept)"
  fi
}
export -f run_one
export ROOT RUNDIR S3 TIMERANGE

# TensorBoard: оставляем v14 events — они не мешают (разные ранги)
echo "=== v15 matrix start: ${#CONFIGS[@]} jobs, parallel=$PARALLEL, $(date) ==="
echo "=== Architecture: PPRFreqAI_1h_ATR_v15 → v9 (single target) ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n 1 -I {} bash -c 'run_one "$@"' _ {}
echo "=== v15 matrix DONE at $(date) ==="
echo "Disk: $(df -h / | tail -1)"
