#!/usr/bin/env bash
# Smoke-проверка v18: каждый конфиг на 2 парах (BTC+DOGE), короткий период.
# Цель — поймать ошибки кода (feature engineering, загрузка funding/mark/BTC, PCA, nogate)
# ДО тяжёлой матрицы. Отдельные identifier (_smoke) → полные модели не засоряются.
# Запуск: cd /root/freqtrade-ai && bash scripts/run_v18_smoke.sh
set -uo pipefail
ROOT=/root/freqtrade-ai
RUNDIR=$ROOT/runs/v18/smoke
SMOKE_TR="20260101-20260120"   # ~3 недели бэктеста (train_period_days=120 берётся до старта)
mkdir -p "$RUNDIR"

CONFIGS=(ref regime deriv volterm allnew pca nogate)
fail=0
for name in "${CONFIGS[@]}"; do
  cfg="/freqtrade/user_data/configs/v18/config_v18_${name}_smoke.json"
  log="$RUNDIR/${name}.log"; t0=$(date +%s)
  printf "[%s] smoke %-10s ... " "$(date +%H:%M:%S)" "$name"
  if docker compose -f $ROOT/docker-compose.yml run --rm freqtrade-freqai backtesting \
      --config "$cfg" --strategy PPRFreqAI_1h_ATR_v18 \
      --freqaimodel XGBoostRegressorMultiTarget \
      --timerange "$SMOKE_TR" --cache none > "$log" 2>&1; then
    # доп.проверка: нет Traceback/Error в логе
    if grep -qiE "Traceback|ValueError|KeyError|Error generating|Exception" "$log"; then
      echo "FAIL (ошибка в логе, $(($(date +%s)-t0))s)"; fail=1
      grep -iE "Traceback|ValueError|KeyError|Exception" "$log" | head -3
    else
      echo "OK ($(($(date +%s)-t0))s)"
    fi
  else
    echo "FAIL (exit!=0, $(($(date +%s)-t0))s)"; fail=1
    tail -5 "$log"
  fi
done

echo
if [ "$fail" -eq 0 ]; then
  echo "✅ ВСЕ SMOKE ПРОЙДЕНЫ — можно запускать полную матрицу"
else
  echo "❌ ЕСТЬ ОШИБКИ — полную матрицу НЕ запускать, чинить код"
fi
# очистка smoke-артефактов (модели/предсказания), чтобы не мешали полному прогону
rm -rf "$ROOT"/models/v18_*_smoke 2>/dev/null
exit $fail
