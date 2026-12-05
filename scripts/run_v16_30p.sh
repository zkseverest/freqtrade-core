#!/usr/bin/env bash
# v16 matrix runner — 6 ранов, ДВУХТАРГЕТНАЯ архитектура (TP/SL + Forward Sharpe).
# Параллельность: 2 × n_jobs=5 = 10 ядер (VPS-2: 6 vCPU → conservative parallel=2).
#
# ⚠️ Архитектура: PPRFreqAI_1h_ATR_v16 → v15 → v9 (807 строк)
#    Таргеты: &-tp_long / &-tp_short + &-fwd_sharpe (Шарп следующих N баров)
#
# Запуск: cd /root/freqtrade-ai && tmux new -s v16matrix 'bash scripts/run_v16_matrix.sh'
# TensorBoard: http://212.8.229.89:6006

set -euo pipefail

ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v16
S3="beget:1659b4b9af66-laudable-luchia/models/v16"
TIMERANGE="20260101-20260501"
PARALLEL=1

mkdir -p "$RUNDIR"

CONFIGS=(
  dual_g3_sm_30p
  single_g3_30p
)
UNUSED=(
  single_g3
  dual_g3
  dual_g3_sm
  dual_g3sm_g7v2
  dual_sm_only
  dual_g3_sm_31p
)

run_one() {
  local name=$1
  local cfg="/freqtrade/user_data/configs/v16/config_v16_${name}_bt.json"
  local id="v16_${name}"
  local log="$RUNDIR/${id}.log"
  local t0=$(date +%s)

  echo "[$(date +%H:%M:%S)] START $id"

  docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
    --config "$cfg" \
    --strategy PPRFreqAI_1h_ATR_v16 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --timerange "$TIMERANGE" \
    --export trades --cache none \
    > "$log" 2>&1 || {
      echo "[$(date +%H:%M:%S)] FAIL $id (see $log)"
      return 1
    }

  echo "[$(date +%H:%M:%S)] DONE  $id ($(($(date +%s)-t0))s)"

  # Архив metadata (для per-pair FI анализа: per-pair → between-pairs)
  if [[ -d "$ROOT/models/$id" ]]; then
    mkdir -p $RUNDIR/metadata_archive/$id
    find $ROOT/models/$id -name '*metadata.json' \
      -exec cp {} $RUNDIR/metadata_archive/$id/ \;

    # S3 sync (модели joblib + tensorboard events + FI html) ДО удаления тяжёлых
    rclone copy $ROOT/models/$id/ $S3/$id/ \
      --transfers 8 --checkers 16 --quiet || \
      echo "WARN: rclone failed for $id"

    # Удалить только тяжёлые бинарники локально (tensorboard/metadata/FI оставить)
    find $ROOT/models/$id -type f \( \
      -name '*_model.joblib' \
      -o -name '*feature_pipeline.pkl' \
      -o -name '*label_pipeline.pkl' \
      -o -name '*trained_df.pkl' \
      -o -name '*trained_dates_df.pkl' \
    \) -delete 2>/dev/null || true

    echo "  S3 sync done → $S3/$id/ , heavy files removed locally"
  fi
}
export -f run_one
export ROOT RUNDIR S3 TIMERANGE

echo "=== v16 matrix start: ${#CONFIGS[@]} jobs, parallel=$PARALLEL, $(date) ==="
echo "=== Architecture: PPRFreqAI_1h_ATR_v16 → v15 → v9 (dual target: TP + Sharpe) ==="
printf "%s\n" "${CONFIGS[@]}" | xargs -P $PARALLEL -n 1 -I {} bash -c 'run_one "$@"' _ {}
echo "=== v16 matrix DONE at $(date) ==="
echo "Disk: $(df -h / | tail -1)"
