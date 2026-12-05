#!/usr/bin/env bash
# v14 matrix runner — 7 ранов на VPS-2 (16 CPU / 16GB).
# Параллельность: 3 × n_jobs=5 = 15 ядер + 1 overhead.
# Wallclock оценка: ⌈7/3⌉ = 3 волны × ~25 мин = ~75 мин.
#
# Запуск: cd /root/freqtrade-ai && bash scripts/run_v14_matrix.sh
# TensorBoard: http://212.8.229.89:6006

set -euo pipefail

ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v14
S3="beget:1659b4b9af66-laudable-luchia/models/v14"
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
  local cfg="/freqtrade/user_data/configs/v14/config_v14_${name}_bt.json"
  local id="v14_${name}"
  local log="$RUNDIR/${id}.log"
  local t0=$(date +%s)

  echo "[$(date +%H:%M:%S)] START $id"

  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" \
    --strategy PPRFreqAI_1h_ATR_v14 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" \
    --export trades --cache none \
    > "$log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] FAIL $id (see $log)"
      return 1
    }

  echo "[$(date +%H:%M:%S)] DONE  $id ($(($(date +%s)-t0))s)"

  # Архив metadata (для FI-анализа per-pair)
  if [[ -d "$ROOT/models/$id" ]]; then
    mkdir -p $RUNDIR/metadata_archive/$id
    find $ROOT/models/$id -name '*metadata.json' \
      -exec cp {} $RUNDIR/metadata_archive/$id/ \;

    # Sync ВСЕГО в S3 (включая tensorboard events и metadata)
    rclone copy $ROOT/models/$id/ $S3/$id/ \
      --transfers 8 --checkers 16 --quiet || \
      echo "WARN: rclone failed for $id"

    # Удаляем только тяжёлые бинарники (~99% размера)
    # TensorBoard events и metadata ОСТАВЛЯЕМ для live мониторинга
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

# Удалить старые TensorBoard events (v13) — правило: оставлять только актуальные
# Иначе TensorBoard ui переполнится runs из прошлой матрицы
echo "Cleaning old tensorboard events (v13)..."
find $ROOT/models -maxdepth 4 -name 'events.out.tfevents.*' \
  -path '*/v13_*/*' -delete 2>/dev/null || true

echo "=== v14 matrix start: ${#CONFIGS[@]} jobs, parallel=$PARALLEL, $(date) ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n 1 -I {} bash -c 'run_one "$@"' _ {}
echo "=== v14 matrix DONE at $(date) ==="
echo "Disk: $(df -h / | tail -1)"
echo "Logs: $RUNDIR/"
echo "TensorBoard: http://212.8.229.89:6006"
