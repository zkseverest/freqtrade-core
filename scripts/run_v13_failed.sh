#!/usr/bin/env bash
# Перезапуск 7 FAILED ранов v13 после фикса spot + диск.
# PARALLEL=2 — снижено с 4 для безопасной нагрузки на диск.

set -euo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v13
S3_PREFIX="beget:1659b4b9af66-laudable-luchia/models/v13"
TIMERANGE="20260101-20260501"
PARALLEL=2

CONFIGS=(
  g1_n24
  g2_n12 g2_n24
  g3_n12 g3_n24
  g4_n12 g4_n24
)

run_one() {
  local name=$1
  local cfg_path="/freqtrade/user_data/configs/v13/config_v13_${name}_bt.json"
  local id="v13_${name}"
  local log="$RUNDIR/${id}.log"
  local started=$(date +%s)

  echo "[$(date +%H:%M:%S)] START $id"

  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg_path" \
    --strategy PPRFreqAI_1h_ATR_v13 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" \
    --export trades --cache none \
    > "$log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] FAIL $id (see $log)"
      return 1
    }

  local elapsed=$(( $(date +%s) - started ))
  echo "[$(date +%H:%M:%S)] DONE  $id (${elapsed}s)"

  if [[ -d "$ROOT/models/$id" ]]; then
    # Архив metadata перед загрузкой
    mkdir -p $RUNDIR/metadata_archive/$id
    find $ROOT/models/$id -name '*metadata.json' -exec cp {} $RUNDIR/metadata_archive/$id/ \;
    find $ROOT/models/$id -name 'feature_importances*' -exec cp {} $RUNDIR/metadata_archive/$id/ \; 2>/dev/null

    rclone copy "$ROOT/models/$id/" "$S3_PREFIX/$id/" --transfers 8 --checkers 16 --quiet || \
      echo "[$(date +%H:%M:%S)] WARN rclone failed for $id"

    # Удалить локально всё кроме metadata (уже в архиве) для экономии диска
    rm -rf "$ROOT/models/$id"
  fi
}
export -f run_one
export ROOT RUNDIR S3_PREFIX TIMERANGE

echo "=== v13 failed re-run start: ${#CONFIGS[@]} jobs, parallel=$PARALLEL ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n 1 -I {} bash -c 'run_one "$@"' _ {}

echo "=== v13 failed re-run DONE at $(date) ==="
echo "Disk: $(df -h / | tail -1)"
