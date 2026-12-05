#!/bin/bash
# v16 Matrix Runner: 10 стратегий × (h=8, h=24).
# После каждой: tar tensorboard + models → S3, удаление локального, чтобы не съесть диск.

set -uo pipefail
SESSION_ID="v16_matrix_$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="/root/freqtrade-ai/sessions/$SESSION_ID"
LOGS_DIR="$SESSION_DIR/logs"
RESULTS_DIR="$SESSION_DIR/results"
TB_TMP="/root/v16_tb_tmp"
mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$TB_TMP"
SUMMARY="$SESSION_DIR/summary.csv"
RUNNER_LOG="$SESSION_DIR/runner.log"
echo "tag,trades,profit_pct,sharpe,calmar,max_dd_pct,pf,wr_pct,duration_min" > "$SUMMARY"

S3="beget:1659b4b9af66-laudable-luchia"
RFLAGS="--s3-no-check-bucket --transfers 2 --retries 5"

STRATEGIES=(
  v16_ppr_rc_h8     v16_ppr_ga_h8     v16_ppr_re_h8     v16_pprob_ga_h8     v16_ppr_fp_h8
  v16_ppr_rc_h24    v16_ppr_ga_h24    v16_ppr_re_h24    v16_pprob_ga_h24    v16_ppr_fp_h24
)
TIMERANGE="20260101-20260401"

log() {
  echo "[$(date '+%H:%M:%S')] $*" | tee -a "$RUNNER_LOG"
}

extract_metrics() {
  python3 - "$1" "$2" "$3" "$SUMMARY" <<'PYEOF'
import sys, re
tag, log_file, dur, csv = sys.argv[1:5]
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
open(csv,"a").write(f"{tag},{trades},{profit},{sharpe},{calmar},{dd},{pf},{wr},{dur}\n")
print(f"{tag}: trades={trades} profit={profit}% sharpe={sharpe} pf={pf} maxdd={dd}%")
PYEOF
}

log "=== START v16 matrix: ${#STRATEGIES[@]} стратегий ==="

# Узнаём какой класс соответствует tag (по конфигу)
get_class() {
  python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['strategy'])" "/root/freqtrade-ai/config_$1.json"
}

for i in "${!STRATEGIES[@]}"; do
  TAG="${STRATEGIES[$i]}"
  CFG="/root/freqtrade-ai/config_${TAG}.json"
  CLS=$(get_class "$TAG")
  LOG="$LOGS_DIR/${TAG}.log"

  log "[$((i+1))/${#STRATEGIES[@]}] $TAG (class=$CLS)"
  rm -rf "/root/freqtrade-ai/models/${TAG}" 2>/dev/null
  T0=$(date +%s)
  (cd /root/freqtrade-ai && docker compose run --rm \
    -e OMP_NUM_THREADS=20 -e MKL_NUM_THREADS=20 -e OPENBLAS_NUM_THREADS=20 \
    -v "$CFG":/freqtrade/user_data/${TAG}_cfg.json:ro \
    freqtrade-freqai backtesting \
    --config /freqtrade/user_data/${TAG}_cfg.json \
    --strategy "$CLS" --timerange "$TIMERANGE" \
    --freqaimodel XGBoostRegressorMultiTarget --export trades) > "$LOG" 2>&1
  RC=$?
  DUR=$(( ($(date +%s) - T0) / 60 ))

  if [[ $RC -eq 0 ]]; then
    log "  ✅ backtest OK ${DUR}m"
    extract_metrics "$TAG" "$LOG" "$DUR" | tee -a "$RUNNER_LOG"
    LATEST=$(ls -t /root/freqtrade-ai/backtest_results/backtest-result-*.json 2>/dev/null | head -1)
    [[ -n "$LATEST" ]] && cp "$LATEST" "$RESULTS_DIR/${TAG}_result.json"

    # Сразу пакуем модель (HTML+metadata+tensorboard) и грузим в S3 — экономим диск
    log "  📦 archive + S3 upload..."
    archive="$TB_TMP/${TAG}.tar.gz"
    tar -czf "$archive" -C /root/freqtrade-ai/models "$TAG" 2>>"$RUNNER_LOG"
    SZ=$(du -sh "$archive" | cut -f1)
    if rclone copyto "$archive" "$S3/models/freqai/v16/${TAG}.tar.gz" $RFLAGS 2>>"$RUNNER_LOG"; then
      log "  ☁️  uploaded $SZ to S3"
      # Удаляем локальные tensorboard данные но оставляем models для FreqUI
      # (HTML+metadata малы, мб 200MB на стратегию)
      find "/root/freqtrade-ai/models/${TAG}" -path "*/tensorboard/*" -delete 2>/dev/null
    else
      log "  ⚠️  S3 upload failed, оставляем модель локально"
    fi
    rm -f "$archive"
  else
    log "  ❌ backtest FAIL rc=$RC"
    tail -3 "$LOG" >> "$RUNNER_LOG"
  fi

  log "  📁 диск: $(df -h / | tail -1 | awk '{print $4 " свободно"}')"
done

# Финальный sync session в S3
log "=== sync session в S3 ==="
rclone sync "$SESSION_DIR/" "$S3/backups/vps2/sessions/$SESSION_ID/" $RFLAGS 2>&1 | tail -3 | tee -a "$RUNNER_LOG"

log "=== ALL DONE ==="
log "Summary:"
cat "$SUMMARY" | tee -a "$RUNNER_LOG"
