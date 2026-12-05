#!/usr/bin/env bash
# =============================================================================
# run_v19_matrix.sh — матрица v19: гиперпараметры XGBoost + FreqAI pipeline
#
# 42 рана / 41 обучение / 1 reuse (lr001_t05)
# 8 батчей: 0=baseline → 1=lr → 2=tree → 3=stoch+penalty → 4=outlier+pca
#           5=noise+wf+data → 6=feature_input
#
# VPS-2: 12 vCPU AMD EPYC, 16GB RAM
# PARALLEL=4 × n_jobs=3 = 12 ядер (полная загрузка без перегруза)
#
# Запуск (на VPS-2):
#   cd /root/freqtrade-ai
#   nohup bash scripts/run_v19_matrix.sh > runs/v19/_main.log 2>&1 &
#   tail -f runs/v19/_main.log
# =============================================================================
set -uo pipefail

ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v19
TIMERANGE="20260101-20260501"
STRATEGY="PPRFreqAI_1h_ATR_v18_fi"
MODEL="XGBoostRegressorMultiTarget"
PARALLEL=4
S3_ENDPOINT="--endpoint-url https://s3.ru1.storage.beget.cloud --profile beget"
S3_BUCKET="s3://1659b4b9af66-laudable-luchia"

mkdir -p "$RUNDIR"

# ─────────────────────────────────────────────────────────────────────────────
run_one() {
    local run_id=$1
    local cfg="/freqtrade/user_data/configs/v19/config_v19_${run_id}_bt.json"
    local log="$RUNDIR/v19_${run_id}.log"
    local t0=$(date +%s)
    echo "[$(date +%H:%M:%S)] START  v19_${run_id}"
    docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
        --config "$cfg" \
        --strategy "$STRATEGY" \
        --freqaimodel "$MODEL" \
        --timerange "$TIMERANGE" \
        --export trades \
        --cache none > "$log" 2>&1 \
        && echo "[$(date +%H:%M:%S)] DONE   v19_${run_id}  ($(($(date +%s)-t0))s)" \
            | tee -a "$RUNDIR/_main.log" \
        || echo "[$(date +%H:%M:%S)] FAIL   v19_${run_id}  ($(($(date +%s)-t0))s) — см. $log" \
            | tee -a "$RUNDIR/_main.log"
}
export -f run_one
export ROOT RUNDIR TIMERANGE STRATEGY MODEL

# ─────────────────────────────────────────────────────────────────────────────
run_batch() {
    local batch_name=$1; shift
    local runs=("$@")
    echo ""
    echo "══════════════════════════════════════════════════════════════"
    echo "  БАТЧ: $batch_name  (${#runs[@]} ранов, PARALLEL=$PARALLEL)"
    echo "  Старт: $(date)"
    echo "══════════════════════════════════════════════════════════════"
    printf "%s\n" "${runs[@]}" \
        | xargs -P $PARALLEL -n1 -I{} bash -c 'run_one "$@"' _ {}
    echo "  Завершён: $(date)"
}

# ─────────────────────────────────────────────────────────────────────────────
reuse_check() {
    local run_id=$1
    local log="$RUNDIR/v19_${run_id}.log"
    local tr fp
    tr=$(grep -c "Training on data" "$log" 2>/dev/null || echo 0)
    fp=$(grep -ci "found.*backtesting prediction" "$log" 2>/dev/null || echo 0)
    echo "  reuse-check v19_${run_id}: Training_on_data=$tr  found_prediction=$fp"
    if [ "$tr" -gt 0 ]; then
        echo "  ⚠️  REUSE FAILED: модель была переобучена (ожидалось reuse)"
    else
        echo "  ✅  REUSE OK"
    fi
}

# ─────────────────────────────────────────────────────────────────────────────
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  v19 МАТРИЦА — старт $(date)       ║"
echo "║  timerange=$TIMERANGE  strategy=$STRATEGY  ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo "" | tee -a "$RUNDIR/_main.log"

# ─── БАТЧ 0: Baseline (ПЕРВЫМ, одиночный) ────────────────────────────────────
echo "--- БАТЧ 0: baseline (anchor, одиночный ран) ---" | tee -a "$RUNDIR/_main.log"
run_one baseline

# ─── БАТЧ 1: Learning Dynamics ───────────────────────────────────────────────
run_batch "1 — Learning Dynamics (lr × n × ES)" \
    lr001 lr001_es50 lr001_es100 lr003_es100 n600 n200

# REUSE: lr001_t05 запускаем ПОСЛЕ того как lr001 обучился
echo ""
echo "--- REUSE: lr001_t05 (identifier=v19_lr001, min_sharpe=0.5) ---" | tee -a "$RUNDIR/_main.log"
run_one lr001_t05
reuse_check lr001_t05

# ─── БАТЧ 2: Tree Complexity ──────────────────────────────────────────────────
run_batch "2 — Tree Complexity (depth, mcw, gamma, lossguide)" \
    depth2 depth4 depth6 mcw50 mcw200 gamma05 lossguide

# ─── БАТЧ 3: Stochastic + Penalty Regularization ─────────────────────────────
run_batch "3 — Stochastic + Penalty Regularization" \
    ss05 ss09 cst05 csl07 l1_01 l1_20 l2_05 l2_10 hiReg

# ─── БАТЧ 4: Outlier Detection + PCA ─────────────────────────────────────────
# Быстрые DI-тесты сначала, медленные SVM/DBSCAN/PCA — в конце
run_batch "4 — Outlier Detection + PCA (SVM/DBSCAN/PCA медленнее)" \
    di_off di25 di40 di05 svm dbscan pca

# ─── БАТЧ 5: Noise + Weight Factor + Data Structure ──────────────────────────
run_batch "5 — Noise + WF + Data Structure" \
    noise0 noise03 wf07 wf10 tr60 tr90 tr180 ts05 ts25

# ─── БАТЧ 6: Feature Engineering Input (PARALLEL=2, изменяют набор фич) ──────
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  БАТЧ 6 — Feature Engineering Input (PARALLEL=2, feature_keep=[])"
echo "  Старт: $(date)"
echo "══════════════════════════════════════════════════════════════"
printf "%s\n" shift1 ipc15 \
    | xargs -P 2 -n1 -I{} bash -c 'run_one "$@"' _ {}
echo "  Завершён: $(date)"

# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  v19 МАТРИЦА — ВСЁ ЗАВЕРШЕНО  $(date)   ║"
echo "╚══════════════════════════════════════════════════════════════╝"

# Итоговая статистика
echo ""
echo "=== ИТОГО ==="
success=$(grep -c "DONE" "$RUNDIR/_main.log" 2>/dev/null || echo 0)
failed=$(grep -c "FAIL" "$RUNDIR/_main.log" 2>/dev/null || echo 0)
echo "  DONE: $success / 42"
echo "  FAIL: $failed"

# Сохранить результаты в S3
echo ""
echo "=== Сохранение результатов в S3 ==="
if command -v aws &>/dev/null; then
    aws s3 sync "$ROOT/backtest_results/" \
        "$S3_BUCKET/backups/vps2/v19_results/" $S3_ENDPOINT \
        && echo "  ✅ S3 sync OK" \
        || echo "  ⚠️  S3 sync FAILED"
else
    echo "  ⚠️  aws CLI не найден, пропускаем S3 sync"
fi
