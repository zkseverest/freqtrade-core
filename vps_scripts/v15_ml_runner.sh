#!/bin/bash
set -uo pipefail
SESSION_ID="v15_ml_$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="/root/freqtrade-ai/sessions/$SESSION_ID"
LOGS_DIR="$SESSION_DIR/logs"
RESULTS_DIR="$SESSION_DIR/results"
mkdir -p "$LOGS_DIR" "$RESULTS_DIR"
STATE="$SESSION_DIR/state.json"
SUMMARY="$SESSION_DIR/summary.csv"
echo "tag,trades,profit_pct,sharpe,calmar,max_dd_pct,pf,wr_pct,duration_min" > "$SUMMARY"

STRATEGIES=(v15_ml_rc v15_ml_re v15_ml_ga)
TOTAL=${#STRATEGIES[@]}
TIMERANGE="20260101-20260401"

cat > "$STATE" <<JSON
{"session_id":"$SESSION_ID","total":$TOTAL,"completed":0,"current_tag":"","errors":[]}
JSON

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

for i in "${!STRATEGIES[@]}"; do
  TAG="${STRATEGIES[$i]}"
  CFG="/root/freqtrade-ai/config_${TAG}.json"
  CLS="PPRFreqAI_${TAG}"
  LOG="$LOGS_DIR/${TAG}.log"
  echo "[$((i+1))/$TOTAL] $TAG" | tee -a "$SESSION_DIR/runner.log"

  rm -rf "/root/freqtrade-ai/models/${TAG}" 2>/dev/null
  T0=$(date +%s)
  (cd /root/freqtrade-ai && docker compose run --rm \
    -e OMP_NUM_THREADS=20 -e MKL_NUM_THREADS=20 -e OPENBLAS_NUM_THREADS=20 \
    -v "$CFG":/freqtrade/user_data/${TAG}_cfg.json:ro \
    freqtrade-freqai backtesting \
    --config /freqtrade/user_data/${TAG}_cfg.json \
    --strategy "$CLS" --timerange "$TIMERANGE" \
    --freqaimodel XGBoostRegressorMultiTarget --export trades) >>"$LOG" 2>&1
  RC=$?
  DUR=$(( ($(date +%s) - T0) / 60 ))
  if [[ $RC -eq 0 ]]; then
    echo "  ✅ OK ${DUR}m" | tee -a "$SESSION_DIR/runner.log"
    extract_metrics "$TAG" "$LOG" "$DUR" | tee -a "$SESSION_DIR/runner.log"
    LATEST=$(ls -t /root/freqtrade-ai/backtest_results/backtest-result-*.json 2>/dev/null | head -1)
    [[ -n "$LATEST" ]] && cp "$LATEST" "$RESULTS_DIR/${TAG}_result.json"
  else
    echo "  ❌ FAIL rc=$RC" | tee -a "$SESSION_DIR/runner.log"
  fi
  python3 -c "import json; d=json.load(open('$STATE')); d['completed']=$((i+1)); d['current_tag']='$TAG'; json.dump(d,open('$STATE','w'),indent=2)"
done
echo "=== DONE ===" | tee -a "$SESSION_DIR/runner.log"
cat "$SUMMARY"
