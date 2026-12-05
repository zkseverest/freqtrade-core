#!/bin/bash
# Запуск Optuna оптимизации с лимитами ресурсов:
#   - 4 CPU ядра (cores 0-3)
#   - 2 GB памяти (virtual address space)

cd /home/dev/trade

taskset -c 0-3 \
  prlimit --as=$((2 * 1024 * 1024 * 1024)) \
  /usr/bin/python3 analytics/orb_optuna.py
