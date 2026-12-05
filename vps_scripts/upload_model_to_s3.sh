#!/bin/bash
# Загрузка обученной FreqAI модели в S3 (beget) и опциональная очистка локальной копии.
#
# Использование:
#   ./upload_model_to_s3.sh <model_id> [--cleanup]
#
# model_id — имя папки в /root/freqtrade-ai/user_data/models/
# --cleanup — удалить локальную копию после успешной загрузки
#
# Логи: /root/logs/s3_uploads.log

set -euo pipefail

MODEL_ID="${1:?usage: $0 <model_id> [--cleanup]}"
CLEANUP="${2:-}"

LOCAL_DIR="/root/freqtrade-ai/user_data/models/${MODEL_ID}"
S3_REMOTE="beget:1659b4b9af66-laudable-luchia/models/freqai/${MODEL_ID}"
LOG_FILE="/root/logs/s3_uploads.log"

mkdir -p "$(dirname "$LOG_FILE")"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

if [[ ! -d "$LOCAL_DIR" ]]; then
    log "ERROR: не найдена локальная директория $LOCAL_DIR"
    exit 1
fi

SIZE=$(du -sh "$LOCAL_DIR" | cut -f1)
log "Upload: $MODEL_ID ($SIZE) → $S3_REMOTE"

# Sync с прогрессом и проверкой
if rclone sync "$LOCAL_DIR" "$S3_REMOTE" \
    --progress \
    --transfers 4 \
    --checkers 8 \
    --stats 30s \
    --log-file "$LOG_FILE" \
    --log-level INFO; then
    log "OK: $MODEL_ID загружена"
else
    log "ERROR: rclone sync вернул $?"
    exit 1
fi

# Verify — проверяем что в S3 действительно есть файлы
REMOTE_COUNT=$(rclone size "$S3_REMOTE" --json | jq -r '.count')
LOCAL_COUNT=$(find "$LOCAL_DIR" -type f | wc -l)

if [[ "$REMOTE_COUNT" != "$LOCAL_COUNT" ]]; then
    log "WARNING: file count mismatch — local=$LOCAL_COUNT remote=$REMOTE_COUNT"
    log "Локальная копия НЕ удалена для безопасности"
    exit 2
fi

log "Verified: $LOCAL_COUNT файлов в S3"

if [[ "$CLEANUP" == "--cleanup" ]]; then
    log "Cleanup: удаляю локальную копию $LOCAL_DIR"
    rm -rf "$LOCAL_DIR"
    log "OK: локальная копия удалена"
else
    log "Локальная копия оставлена (без --cleanup)"
fi

log "Done: $MODEL_ID"
