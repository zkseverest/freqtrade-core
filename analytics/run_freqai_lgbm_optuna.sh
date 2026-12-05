#!/bin/bash
# Запуск Optuna ML-оптимизации LightGBM с лимитами ресурсов:
#   - 4 CPU ядра (cores 0-3)
#   - 4 GB памяти (virtual address space)

cd /home/dev/trade

taskset -c 0-3 \
  prlimit --as=$((4 * 1024 * 1024 * 1024)) \
  /usr/bin/python3 analytics/freqai_lgbm_optuna.py
