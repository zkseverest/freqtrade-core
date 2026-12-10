#!/usr/bin/env bash
set -euo pipefail
cd /root/freqtrade-ai

OUT_DIR="/root/freqtrade-ai/backtest_results/mr_oos_dec2026_v2"
CFG_DIR="/freqtrade/user_data/configs_mr/oos_20260601_20261207_v2"
mkdir -p "$OUT_DIR/_run"

run_one() {
    local name="$1"
    local strat="$2"
    local notes="$3"
    local stage="$OUT_DIR/_run/$name"
    rm -rf "$stage"
    mkdir -p "$stage"
    chown 1000:1000 "$stage"
    echo ">>> [$(date -u +%H:%M:%S)] START $name ($strat)"
    docker compose run --rm freqtrade-freqai backtesting \
        --config "$CFG_DIR/${name}.json" \
        --strategy "$strat" \
        --strategy-path /freqtrade/user_data/strategies_mr \
        --timerange 20220101-20261208 \
        --timeframe-detail 1h \
        --cache none \
        --backtest-directory "/freqtrade/user_data/backtest_results/mr_oos_dec2026_v2/_run/$name" \
        --export trades \
        --notes "$notes" > "$OUT_DIR/${name}.log" 2>&1
    local zfile
    zfile=$(ls -1t "$stage"/backtest-result-*.zip | head -1)
    cp -a "$zfile" "$OUT_DIR/${name}.zip"
    python3 /root/freqtrade-ai/scripts/publish_to_frequi.py \
        --root /root/freqtrade-ai/backtest_results \
        --notes "$notes" \
        "$OUT_DIR/${name}.zip"
    echo "<<< [$(date -u +%H:%M:%S)] DONE  $name -> $OUT_DIR/${name}.zip"
}

# 1. Быстрая партия (Baseline, ATRq, K1/K4 PredFile)
run_one "oos_bot41_k2_noml"           "MRRangeBaseline" "MR Dec2026 v2 | oos_bot41_k2_noml (06.26-12.26, 35p, natri, L10, mot30)"
run_one "oos_bot42_k2_atrq"           "MRRangeATRq"     "MR Dec2026 v2 | oos_bot42_k2_atrq (06.26-12.26, 35p, ATRq pf 0.4/100, natri, L10)"
run_one "oos_k1_bb2_noml"             "MRRangeBaseline" "MR Dec2026 v2 | oos_k1_bb2_noml (06.26-12.26, 35p, K1 BB2, L3, mot30)"
run_one "oos_k1_bb2_ml_c7"            "MRRangePredFile" "MR Dec2026 v2 (fixed) | oos_k1_bb2_ml_c7 (06.26-12.26, r_k1_1444 mask-only, c=7)"
run_one "oos_k4_dc20_noml"            "MRRangeBaseline" "MR Dec2026 v2 | oos_k4_dc20_noml (06.26-12.26, 35p, K4 DC20, L3, mot30)"
run_one "oos_k4_dc20_ml_mae13_w3h"    "MRRangePredFile" "MR Dec2026 v2 (fixed) | oos_k4_dc20_ml_mae13_w3h (06.26-12.26, mae_13 w3h m_any, c=30)"
run_one "full2026_bot41"              "MRRangeBaseline" "MR Dec2026 v2 | full2026_bot41 (01.26-12.26, 35p, K2 noML, natri, L10)"
run_one "full2026_bot42"              "MRRangeATRq"     "MR Dec2026 v2 | full2026_bot42 (01.26-12.26, 35p, K2+ATRq, natri, L10)"

# 2. Партия MRRangePooled (исправленные фичи P@m_k2_388, other_frac=0, dp=70)
run_one "oos_bot43_k2_ml_ext12"       "MRRangePooled"   "MR Dec2026 v2 (fixed P@k2) | oos_bot43_k2_ml_ext12 (06.26-12.26, 35p, fix100, L10, mot25)"
run_one "oos_bot43_k2_ml_ext12_natri" "MRRangePooled"   "MR Dec2026 v2 (fixed P@k2) | oos_bot43_k2_ml_ext12_natri (06.26-12.26, 35p, natri, L10, mot25)"
run_one "full2026_bot43"              "MRRangePooled"   "MR Dec2026 v2 (fixed P@k2) | full2026_bot43 (01.26-12.26, 35p, fix100, L10, mot25)"

echo "=== ALL 11 BACKTESTS v2 COMPLETED ==="
