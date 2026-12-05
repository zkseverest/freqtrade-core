#!/bin/bash
# Запуск Optuna оптимизации InsideBarStrategy v1.2.7
# Использование:
#   bash analytics/run_ibs_v127_optuna.sh
#   или в фоне через tmux:
#     tmux new -s ibs_optuna
#     bash analytics/run_ibs_v127_optuna.sh
#     Ctrl+B, D — отсоединиться

set -e
cd /home/dev/trade

echo ""
echo "========================================="
echo " InsideBarStrategy v1.2.7 — Optuna"
echo " Дашборд: http://77.73.232.19:8095/"
echo "========================================="
echo ""

# Ограничение ресурсов: 4 ядра / 4GB RAM
exec python3 -u analytics/ibs_v127_optuna.py
