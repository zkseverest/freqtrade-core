#!/bin/bash
# v17 Runner: 5 train_period_days вариаций re_h24 на 10 топ-парах.
set -uo pipefail
SESSION_ID="v17_$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="/root/freqtrade-ai/sessions/$SESSION_ID"
LOGS_DIR="$SESSION_DIR/logs"
RESULTS_DIR="$SESSION_DIR/results"
TMP_TAR="/root/v17_tar"
mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$TMP_TAR"
SUMMARY="$SESSION_DIR/summary.csv"
RUNNER_LOG="$SESSION_DIR/runner.log"
echo "tag,train_days,trades,profit_pct,sharpe,calmar,max_dd_pct,pf,wr_pct,duration_min" > "$SUMMARY"

S3="beget:1659b4b9af66-laudable-luchia"
RFLAGS="--s3-no-check-bucket --transfers 2 --retries 5"

STRATEGIES=(v17_re_h24_t30 v17_re_h24_t60 v17_re_h24_t90 v17_re_h24_t180 v17_re_h24_t365)
TRAIN_DAYS=(30 60 90 180 365)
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

log "=== START v17: 5 train_period вариаций на 10 парах (6 vCPU) ==="

for i in "${!STRATEGIES[@]}"; do
  TAG="${STRATEGIES[$i]}"
  TPDAYS="${TRAIN_DAYS[$i]}"
  CFG="/root/freqtrade-ai/config_${TAG}.json"
  LOG="$LOGS_DIR/${TAG}.log"
  log "[$((i+1))/5] $TAG (train_period=${TPDAYS}d)"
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
    log "  ✅ backtest OK ${DUR}m"
    extract_metrics "$TAG" "$LOG" "$DUR" "$TPDAYS" | tee -a "$RUNNER_LOG"
    LATEST=$(ls -t /root/freqtrade-ai/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
    [[ -n "$LATEST" ]] && cp "$LATEST" "$RESULTS_DIR/${TAG}_result.zip"

    # tar.gz + S3 (модель не съест диск)
    log "  📦 archive → S3..."
    archive="$TMP_TAR/${TAG}.tar.gz"
    tar -czf "$archive" -C /root/freqtrade-ai/models "$TAG" 2>>"$RUNNER_LOG"
    SZ=$(du -sh "$archive" | cut -f1)
    if rclone copyto "$archive" "$S3/models/freqai/v17/${TAG}.tar.gz" $RFLAGS 2>>"$RUNNER_LOG"; then
      log "  ☁️  uploaded $SZ"
      # Удаляем TB для экономии диска (модель оставляем для FI)
      find "/root/freqtrade-ai/models/${TAG}" -path "*/tensorboard/*" -delete 2>/dev/null
    fi
    rm -f "$archive"
  else
    log "  ❌ backtest FAIL rc=$RC"
    tail -3 "$LOG" >> "$RUNNER_LOG"
  fi
  log "  📁 disk: $(df -h / | tail -1 | awk '{print $4 " free"}')"
done

log "=== sync session → S3 ==="
rclone sync "$SESSION_DIR/" "$S3/backups/vps2/sessions/$SESSION_ID/" $RFLAGS 2>&1 | tail -3 | tee -a "$RUNNER_LOG"

log "=== ALL DONE ==="
cat "$SUMMARY" | tee -a "$RUNNER_LOG"
