#!/usr/bin/env bash
# Свип порогов pinbar i90+ST (§20.1): t0{03,05,09} × t1{82,90,98}. 15 курированных пар, reuse.
set -u
ROOT=/root/freqtrade-ai; LOGDIR=$ROOT/runs/pbsw; TR=20250101-20260101
STR=PPRFreqAI_TC_F0nf_noPPR
mkdir -p "$LOGDIR"; : > "$LOGDIR/run.log"
for t0 in t03 t05 t09; do
  for g in g82 g90 g98; do
    name=pbsw_${t0}_${g}
    docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
      --config user_data/configs/pbsw/config_$name.json --strategy $STR \
      --freqaimodel XGBoostRegressorMultiTarget --timerange $TR --export trades \
      > "$LOGDIR/$name.log" 2>&1
    MERGE=$(grep -c MergeError "$LOGDIR/$name.log")
    RES=$(ls -t $ROOT/backtest_results/backtest-result-*.zip 2>/dev/null | head -1)
    if [ "$MERGE" = "0" ]; then LINE=$(python3 $ROOT/scripts/parse_bt_metrics.py "$RES" "$name" 2>/dev/null); else LINE="$name MergeErr"; fi
    echo "$LINE" | tee -a "$LOGDIR/run.log"
  done
done
echo "ALLDONE: $(date -u)" >> "$LOGDIR/run.log"
