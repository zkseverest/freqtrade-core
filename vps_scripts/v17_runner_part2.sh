#!/bin/bash
# v17 part 2 — добиваем t180 и t365 БЕЗ удаления TB.
set -uo pipefail
SESSION_DIR=$(cat /root/freqtrade-ai/sessions/CURRENT_V17)
LOGS_DIR="$SESSION_DIR/logs"
RESULTS_DIR="$SESSION_DIR/results"
mkdir -p "$LOGS_DIR" "$RESULTS_DIR"
SUMMARY="$SESSION_DIR/summary.csv"
RUNNER_LOG="$SESSION_DIR/runner.log"
TMP_TAR="/root/v17_tar"
mkdir -p "$TMP_TAR"

S3="beget:1659b4b9af66-laudable-luchia"
RFLAGS="--s3-no-check-bucket --transfers 2 --retries 5"

STRATEGIES=(v17_re_h24_t180 v17_re_h24_t365)
TRAIN_DAYS=(180 365)
TIMERANGE="20260101-20260401"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$RUNNER_LOG"; }

extract_metrics() {
  local TAG="$1" LOG="$2" DUR="$3" TPDAYS="$4"
  python3 - "$TAG" "$LOG" "$DUR" "$SUMMARY" "$TPDAYS" <<'PYEOF'
import sys, re
tag, log_file, dur, csv, tpdays = sys.argv[1:6]
text = open(log_file).read()
def f(p, d="NA"):
    m = re.search(p, text); return m.group(1).strip() if m else d
trades = f(r"Total/Daily Avg Trades\s*│\s*(\d+)\s*/", "0")
profit = f(r"Total profit %\s*│\s*([-\d.]+)%", "0")
sharpe = f(r"Sharpe \(closed trades\)\s*│\s*([-\d.]+)", "0")
calmar = f(r"Calmar \(closed trades\)\s*│\s*([-\d.]+)", "0")
pf = f(r"Profit factor\s*│\s*([\d.]+)", "0")
dd = f(r"Max % of account underwater\s*│\s*([\d.]+)%", "0")
m = re.findall(r"│\s*\d+\s*│\s*[-\d.]+\s*│\s*[-\d.]+\s*│\s*[-\d.]+\s*│\s*[^│]+│\s*\d+\s+\d+\s+\d+\s+([\d.]+)\s*│", text)
wr = m[-1] if m else "0"
open(csv,"a").write(f"{tag},{tpdays},{trades},{profit},{sharpe},{calmar},{dd},{pf},{wr},{dur}\n")
print(f"{tag} (train={tpdays}d): trades={trades} profit={profit}% sharpe={sharpe} pf={pf} maxdd={dd}%")
PYEOF
}

log "=== START v17 part 2: t180, t365 (TB сохраняем) ==="

for i in "${!STRATEGIES[@]}"; do
  TAG="${STRATEGIES[$i]}"
  TPDAYS="${TRAIN_DAYS[$i]}"
  CFG="/root/freqtrade-ai/config_${TAG}.json"
  LOG="$LOGS_DIR/${TAG}.log"
  log "[$((i+1))/2] $TAG (train=${TPDAYS}d)"
  rm -rf "/root/freqtrade-ai/models/${TAG}" 2>/dev/null

  T0=$(date +%s)
  (cd /root/freqtrade-ai && docker compose run --rm \
    -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 -e OPENBLAS_NUM_THREADS=6 \
    -v "$CFG":/freqtrade/user_data/${TAG}_cfg.json:ro \
    freqtrade-freqai backtesting \
    --config /freqtrade/user_data/${TAG}_cfg.json \
    --strategy PPRFreqAI_v15_ppr_re --timerange "$TIMERANGE" \
    --freqaimodel XGBoostRegressorMultiTarget --export trades) > "$LOG" 2>&1
  RC=$?
  DUR=$(( ($(date +%s) - T0) / 60 ))

  if [[ $RC -eq 0 ]]; then
    log "  ✅ OK ${DUR}m"
    extract_metrics "$TAG" "$LOG" "$DUR" "$TPDAYS" | tee -a "$RUNNER_LOG"
    LATEST=$(ls -t /root/freqtrade-ai/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
    [[ -n "$LATEST" ]] && cp "$LATEST" "$RESULTS_DIR/${TAG}_result.zip"
    # Архив → S3, НО TB ОСТАВЛЯЕМ локально
    archive="$TMP_TAR/${TAG}.tar.gz"
    tar -czf "$archive" -C /root/freqtrade-ai/models "$TAG" 2>>"$RUNNER_LOG"
    SZ=$(du -sh "$archive" | cut -f1)
    rclone copyto "$archive" "$S3/models/freqai/v17/${TAG}.tar.gz" $RFLAGS 2>>"$RUNNER_LOG" \
      && log "  ☁️  uploaded $SZ"
    rm -f "$archive"
  else
    log "  ❌ FAIL rc=$RC"
    tail -3 "$LOG" >> "$RUNNER_LOG"
  fi
  log "  📁 disk: $(df -h / | tail -1 | awk '{print $4}')"
done

log "=== sync session → S3 ==="
rclone sync "$SESSION_DIR/" "$S3/backups/vps2/sessions/$(basename $SESSION_DIR)/" $RFLAGS 2>&1 | tail -3 | tee -a "$RUNNER_LOG"

log "=== ALL DONE ==="
cat "$SUMMARY" | tee -a "$RUNNER_LOG"
