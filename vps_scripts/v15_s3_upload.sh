#!/bin/bash
set -uo pipefail
S3="beget:1659b4b9af66-laudable-luchia"
RFLAGS="--s3-no-check-bucket --transfers 4 --retries 3"
TMP="/root/v15_archives"
LOG="/root/logs/v15_s3_upload.log"
mkdir -p "$TMP" "$(dirname "$LOG")"

log() {
  echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"
}

log "=== START sessions sync ==="
rclone sync /root/freqtrade-ai/sessions/v15_matrix_20260523_164709/ "$S3/backups/vps2/sessions/v15_matrix_20260523_164709/" $RFLAGS 2>&1 | tail -3 | tee -a "$LOG"
rclone sync /root/freqtrade-ai/sessions/v15_ml_20260523_202815/ "$S3/backups/vps2/sessions/v15_ml_20260523_202815/" $RFLAGS 2>&1 | tail -3 | tee -a "$LOG"
rclone copy /root/freqtrade-ai/sessions/v15_fi_analysis.csv "$S3/backups/vps2/sessions/" $RFLAGS 2>&1 | tail -2 | tee -a "$LOG"

log "=== START models tar+upload (20 strategies) ==="
SUCCESS=0
FAIL=0
for dir in /root/freqtrade-ai/models/v15_*/; do
    tag=$(basename "$dir")
    archive="$TMP/${tag}.tar.gz"
    log "[$tag] tarring..."
    if ! tar -czf "$archive" -C /root/freqtrade-ai/models "$tag" 2>>"$LOG"; then
        log "  ❌ tar failed"
        FAIL=$((FAIL+1))
        continue
    fi
    SZ=$(du -sh "$archive" | cut -f1)
    log "[$tag] uploading $SZ → S3..."
    if rclone copyto "$archive" "$S3/models/freqai/v15/${tag}.tar.gz" $RFLAGS 2>>"$LOG"; then
        log "  ✅ $tag"
        SUCCESS=$((SUCCESS+1))
    else
        log "  ❌ upload failed"
        FAIL=$((FAIL+1))
    fi
    rm -f "$archive"
done

log "=== DONE: $SUCCESS success, $FAIL failed ==="
log "=== S3 контент ==="
rclone ls "$S3/models/freqai/v15/" $RFLAGS 2>&1 | wc -l | xargs -I {} log "Total archives in S3: {}"
df -h / | tail -1 | tee -a "$LOG"
