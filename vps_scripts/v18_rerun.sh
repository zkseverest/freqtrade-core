#!/bin/bash
# v18 re-run: спот VWAP-only (убран сырой объём). Сравнение с v17_re_h24_t60 и старым v18.
set -uo pipefail
TAG="v18_spot_h24_t60"
CFG="/root/freqtrade-ai/config_${TAG}.json"
SESSION_DIR="/root/freqtrade-ai/sessions/v18_vwap_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SESSION_DIR/logs" "$SESSION_DIR/results"
LOG="$SESSION_DIR/logs/${TAG}.log"
RUNNER_LOG="$SESSION_DIR/runner.log"
TIMERANGE="20260101-20260401"
S3="beget:1659b4b9af66-laudable-luchia"
RFLAGS="--s3-no-check-bucket --transfers 2 --retries 5"
log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$RUNNER_LOG"; }

log "=== v18 VWAP-only re-run (6 vCPU) ==="
log "удаляю старую модель для переобучения"
rm -rf "/root/freqtrade-ai/models/${TAG}"

T0=$(date +%s)
(cd /root/freqtrade-ai && docker compose run --rm \
  -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e OPENBLAS_NUM_THREADS=6 \
  -v "$CFG":/freqtrade/user_data/${TAG}_cfg.json:ro \
  freqtrade-freqai backtesting \
  --config /freqtrade/user_data/${TAG}_cfg.json \
  --strategy PPRFreqAI_v18_spot --timerange "$TIMERANGE" \
  --freqaimodel XGBoostRegressorMultiTarget --export trades) > "$LOG" 2>&1
RC=$?
DUR=$(( ($(date +%s) - T0) / 60 ))

if [[ $RC -eq 0 ]]; then
  log "✅ backtest OK ${DUR}m"
  grep -E "Total profit %|Sharpe \(closed|Calmar \(closed|Profit factor|Max % of account|Total/Daily Avg Trades" "$LOG" | tee -a "$RUNNER_LOG"
  LATEST=$(ls -t /root/freqtrade-ai/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
  [[ -n "$LATEST" ]] && cp "$LATEST" "$SESSION_DIR/results/${TAG}_result.zip" && log "результат: $LATEST"
  log "📦 archive → S3 (модель и TB остаются на диске)"
  tar -czf "/root/${TAG}.tar.gz" -C /root/freqtrade-ai/models "$TAG" 2>>"$RUNNER_LOG"
  rclone copyto "/root/${TAG}.tar.gz" "$S3/models/freqai/v18/${TAG}_vwap.tar.gz" $RFLAGS 2>>"$RUNNER_LOG" && log "☁️ uploaded"
  rm -f "/root/${TAG}.tar.gz"
else
  log "❌ FAIL rc=$RC"; tail -20 "$LOG" | tee -a "$RUNNER_LOG"
fi
log "📁 disk: $(df -h / | tail -1 | awk '{print $4" free"}')"
log "=== DONE === ($SESSION_DIR)"
echo "$SESSION_DIR" > /root/v18_last_session.txt
