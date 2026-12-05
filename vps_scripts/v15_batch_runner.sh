#!/bin/bash
# v15 Matrix Batch Runner: последовательный запуск 15 backtest на 1кв 2026.
#
# Использование (на VPS-2):
#   tmux new -d -s v15 "bash /root/scripts/v15_batch_runner.sh"
#   tmux attach -t v15  (Ctrl-B D — detach)
#
# Контроль:
#   cat /root/freqtrade-ai/sessions/v15_matrix_*/state.json | jq
#   tail -50 /root/freqtrade-ai/sessions/v15_matrix_*/logs/<tag>.log

set -uo pipefail

SESSION_ID="v15_matrix_$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="/root/freqtrade-ai/sessions/$SESSION_ID"
LOGS_DIR="$SESSION_DIR/logs"
RESULTS_DIR="$SESSION_DIR/results"
mkdir -p "$LOGS_DIR" "$RESULTS_DIR"
echo "$SESSION_ID" > /root/freqtrade-ai/sessions/CURRENT_V15

# 15 стратегий в порядке выполнения (PPR первым — baseline, потом сравнения)
STRATEGIES=(
  v15_ppr_rc      v15_ppr_re      v15_ppr_ga
  v15_pin_rc      v15_pin_re      v15_pin_ga
  v15_pprpin_rc   v15_pprpin_re   v15_pprpin_ga
  v15_pprob_rc    v15_pprob_re    v15_pprob_ga
  v15_all_rc      v15_all_re      v15_all_ga
)
TOTAL=${#STRATEGIES[@]}
TIMERANGE="20260101-20260401"

STATE="$SESSION_DIR/state.json"
SUMMARY="$SESSION_DIR/summary.csv"
echo "tag,trades,profit_pct,sharpe,calmar,max_dd_pct,pf,wr_pct,duration_min" > "$SUMMARY"

# Инициализация state
cat > "$STATE" <<EOF
{
  "session_id": "$SESSION_ID",
  "started_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "total": $TOTAL,
  "completed": 0,
  "current_idx": 0,
  "current_tag": "",
  "current_started_at": "",
  "errors": [],
  "results": {}
}
EOF

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$SESSION_DIR/runner.log"
}

extract_metrics() {
  # Парсит metric блок из лога и сохраняет в CSV
  local tag="$1" log_file="$2" duration_min="$3"
  python3 - "$tag" "$log_file" "$duration_min" "$SUMMARY" <<'PYEOF'
import sys, re
tag, log_file, dur, summary_csv = sys.argv[1:5]
try:
    text = open(log_file).read()
except FileNotFoundError:
    print(f"NO_LOG", file=sys.stderr); sys.exit(0)

def find(pattern, default="NA"):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default

trades = find(r"Total/Daily Avg Trades\s*│\s*(\d+)\s*/", "0")
profit_pct = find(r"Total profit %\s*│\s*([-\d.]+)%", "0")
sharpe = find(r"Sharpe \(closed trades\)\s*│\s*([-\d.]+)", "0")
calmar = find(r"Calmar \(closed trades\)\s*│\s*([-\d.]+)", "0")
pf = find(r"Profit factor\s*│\s*([\d.]+)", "0")
max_dd = find(r"Max % of account underwater\s*│\s*([\d.]+)%", "0")
# WR из summary table (последняя)
m = re.findall(r"│\s*\d+\s*│\s*[-\d.]+\s*│\s*[-\d.]+\s*│\s*[-\d.]+\s*│\s*[^│]+│\s*\d+\s+\d+\s+\d+\s+([\d.]+)\s*│", text)
wr = m[-1] if m else "0"

with open(summary_csv, "a") as f:
    f.write(f"{tag},{trades},{profit_pct},{sharpe},{calmar},{max_dd},{pf},{wr},{dur}\n")
print(f"{tag}: trades={trades} profit={profit_pct}% sharpe={sharpe} pf={pf} maxdd={max_dd}% wr={wr}%")
PYEOF
}

update_state() {
  python3 - "$STATE" "$@" <<'PYEOF'
import json, sys
from datetime import datetime, timezone
path = sys.argv[1]
data = json.load(open(path))
# args: key value [key value ...]
for i in range(2, len(sys.argv), 2):
    k, v = sys.argv[i], sys.argv[i+1]
    if k in ("completed", "current_idx"):
        v = int(v)
    data[k] = v
data["last_update"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
json.dump(data, open(path, "w"), indent=2)
PYEOF
}

T_BATCH=$(date +%s)
log "=== START matrix $SESSION_ID — $TOTAL strategies ==="

for i in "${!STRATEGIES[@]}"; do
  TAG="${STRATEGIES[$i]}"
  CFG="/root/freqtrade-ai/config_${TAG}.json"
  STRAT_CLASS="PPRFreqAI_${TAG}"
  STEP_LOG="$LOGS_DIR/${TAG}.log"

  log "--- [$((i+1))/$TOTAL] $TAG ---"
  update_state current_idx "$i" current_tag "$TAG" current_started_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  # Чистим старые модели для этого identifier (на случай повторного запуска)
  rm -rf "/root/freqtrade-ai/models/${TAG}" 2>/dev/null

  T_STEP=$(date +%s)
  (cd /root/freqtrade-ai && docker compose run --rm -e OMP_NUM_THREADS=20 -e MKL_NUM_THREADS=20 -e OPENBLAS_NUM_THREADS=20 \
    -v "$CFG":/freqtrade/user_data/${TAG}_cfg.json:ro \
    freqtrade-freqai backtesting \
    --config /freqtrade/user_data/${TAG}_cfg.json \
    --strategy "$STRAT_CLASS" \
    --timerange "$TIMERANGE" \
    --freqaimodel XGBoostRegressorMultiTarget \
    --export trades) >>"$STEP_LOG" 2>&1
  RC=$?
  DURATION=$(( ($(date +%s) - T_STEP) / 60 ))

  if [[ $RC -eq 0 ]]; then
    log "  ✅ OK за ${DURATION}m"
    extract_metrics "$TAG" "$STEP_LOG" "$DURATION" | tee -a "$SESSION_DIR/runner.log"
    # Сохраняем backtest_results
    LATEST_BT=$(ls -t /root/freqtrade-ai/backtest_results/backtest-result-*.json 2>/dev/null | head -1)
    if [[ -n "$LATEST_BT" ]]; then
      cp "$LATEST_BT" "$RESULTS_DIR/${TAG}_result.json"
    fi
  else
    log "  ❌ FAIL rc=$RC за ${DURATION}m. См. $STEP_LOG"
    echo "${TAG},FAIL,FAIL,FAIL,FAIL,FAIL,FAIL,FAIL,${DURATION}" >> "$SUMMARY"
    python3 - "$STATE" "$TAG" "$RC" <<'PYEOF'
import json, sys
path, tag, rc = sys.argv[1:4]
data = json.load(open(path))
data["errors"].append({"tag": tag, "rc": rc})
json.dump(data, open(path,"w"), indent=2)
PYEOF
  fi

  update_state completed "$((i+1))"
  ELAPSED_M=$(( ($(date +%s) - T_BATCH) / 60 ))
  AVG=$(( ELAPSED_M / (i+1) ))
  REMAIN=$(( AVG * (TOTAL - i - 1) ))
  log "  Прогресс: ${ELAPSED_M}m elapsed, ~${REMAIN}m осталось"
done

log "=== ALL DONE: $((($(date +%s) - T_BATCH) / 60))m ==="
update_state current_tag "DONE" status "all_completed"
log "Summary CSV: $SUMMARY"
cat "$SUMMARY"
