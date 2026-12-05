#!/usr/bin/env python3
"""
Optuna-оптимизация min_bar_size_pct и max_bar_size_pct для PriceActionH4_v2_5.

Цель: максимизировать суммарный профит (profit_total %)
      при ограничении Profit Factor >= 1.5 и минимум 30 сделок.

Метод: для каждого trial патчим default-значения DecimalParameter в стратегии,
       запускаем docker backtest, парсим zip-результат.
"""

import re
import sys
import time
import zipfile
import json
import subprocess
import optuna
import os
from pathlib import Path

# ── Пути ─────────────────────────────────────────────────────────────────────
STRATEGY_FILE = Path("/home/dev/trade/user_data/strategies/PriceActionH4_v2_5.py")
CONFIG_FILE   = "/freqtrade/user_data/config_pah4_v2_5.json"
RESULTS_DIR   = Path("/home/dev/trade/user_data/backtest_results")
DB_PATH       = "sqlite:////home/dev/trade/analytics/orb_optuna.db"
STUDY_NAME    = "pah4_v2_5_barsize"
TIMERANGE     = "20250101-20260101"

# ── Ограничения ───────────────────────────────────────────────────────────────
MIN_TRADES    = 30     # минимум сделок для валидного trial
MIN_PF        = 1.5    # ограничение по Profit Factor
PENALTY       = 0.0    # возвращаем если ограничения не выполнены

# ── Пространство поиска ───────────────────────────────────────────────────────
# min_bar_size_pct: 0.0 – 15.0 (шаг 0.5), 0.0 = фильтр выкл
# max_bar_size_pct: 0.0 – 30.0 (шаг 0.5), 0.0 = фильтр выкл
MIN_BAR_RANGE = (0.0, 15.0)
MAX_BAR_RANGE = (0.0, 30.0)
STEP          = 0.5


def patch_strategy(min_val: float, max_val: float) -> str:
    """Патчим default-значения параметров в стратегии. Возвращает оригинальный текст."""
    original = STRATEGY_FILE.read_text()

    # Заменяем default= у min_bar_size_pct
    patched = re.sub(
        r'(min_bar_size_pct\s*=\s*DecimalParameter\([^)]*default=)\d+\.?\d*',
        lambda m: m.group(1) + str(min_val),
        original
    )
    # Заменяем default= у max_bar_size_pct
    patched = re.sub(
        r'(max_bar_size_pct\s*=\s*DecimalParameter\([^)]*default=)\d+\.?\d*',
        lambda m: m.group(1) + str(max_val),
        patched
    )
    # Расширяем диапазон min_bar_size_pct до 15.0
    patched = re.sub(
        r'(min_bar_size_pct\s*=\s*DecimalParameter\()\d+\.?\d*,\s*\d+\.?\d*',
        r'\g<1>0.0, 15.0',
        patched
    )
    # Расширяем диапазон max_bar_size_pct до 30.0
    patched = re.sub(
        r'(max_bar_size_pct\s*=\s*DecimalParameter\()\d+\.?\d*,\s*\d+\.?\d*',
        r'\g<1>0.0, 30.0',
        patched
    )

    STRATEGY_FILE.write_text(patched)
    return original


def restore_strategy(original: str) -> None:
    """Восстанавливаем оригинальный текст стратегии."""
    STRATEGY_FILE.write_text(original)


def run_backtest() -> dict:
    """Запускает docker backtest и возвращает метрики."""
    cmd = [
        "docker", "compose", "run", "--rm", "freqtrade",
        "backtesting",
        "--strategy", "PriceActionH4_v2_5",
        "--config", CONFIG_FILE,
        "--timerange", TIMERANGE,
        "--export", "trades",
        "--cache", "none",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True, text=True,
        cwd="/home/dev/trade"
    )

    # Находим последний zip-файл результатов
    zips = sorted(RESULTS_DIR.glob("backtest-result-*.zip"), key=lambda p: p.stat().st_mtime)
    if not zips:
        return {}

    latest = zips[-1]
    try:
        with zipfile.ZipFile(latest) as z:
            names = [n for n in z.namelist() if n.endswith('.json') and 'meta' not in n]
            if not names:
                return {}
            with z.open(names[0]) as f:
                data = json.load(f)
    except Exception:
        return {}

    strat_key = list(data.get('strategy', {}).keys())
    if not strat_key:
        return {}

    r = data['strategy'][strat_key[0]]
    return {
        'total_trades':  r.get('total_trades', 0),
        'profit_total':  r.get('profit_total', 0.0) * 100,   # в %
        'profit_factor': r.get('profit_factor', 0.0),
        'max_drawdown':  r.get('max_drawdown_account', 0.0) * 100,
        'sharpe':        r.get('sharpe', 0.0),
        'sqn':           r.get('sqn', 0.0),
        'winrate':       r.get('wins', 0) / max(r.get('total_trades', 1), 1) * 100,
    }


def objective(trial: optuna.Trial) -> float:
    min_bar = trial.suggest_float("min_bar_size_pct", *MIN_BAR_RANGE, step=STEP)
    max_bar = trial.suggest_float("max_bar_size_pct", *MAX_BAR_RANGE, step=STEP)

    # max_bar должен быть > min_bar (или 0 = выкл)
    if max_bar > 0 and max_bar <= min_bar:
        return PENALTY

    print(f"\n[Trial {trial.number}] min={min_bar:.1f}%  max={max_bar:.1f}%")

    original = patch_strategy(min_bar, max_bar)
    try:
        metrics = run_backtest()
    finally:
        restore_strategy(original)

    if not metrics:
        print("  → Нет данных")
        return PENALTY

    n      = metrics['total_trades']
    pf     = metrics['profit_factor']
    profit = metrics['profit_total']
    dd     = metrics['max_drawdown']
    sqn    = metrics['sqn']

    print(f"  → n={n}  PF={pf:.3f}  Profit={profit:.2f}%  DD={dd:.2f}%  SQN={sqn:.3f}")

    # Логируем дополнительные метрики для дашборда
    trial.set_user_attr("total_trades",  n)
    trial.set_user_attr("profit_factor", round(pf, 3))
    trial.set_user_attr("max_drawdown",  round(dd, 2))
    trial.set_user_attr("sharpe",        round(metrics['sharpe'], 3))
    trial.set_user_attr("sqn",           round(sqn, 3))
    trial.set_user_attr("winrate",       round(metrics['winrate'], 1))

    # Ограничения
    if n < MIN_TRADES:
        print(f"  → ОТКЛОНЁН: мало сделок ({n} < {MIN_TRADES})")
        return PENALTY
    if pf < MIN_PF:
        print(f"  → ОТКЛОНЁН: PF={pf:.3f} < {MIN_PF}")
        return PENALTY

    return profit


if __name__ == "__main__":
    n_trials = 150
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--trials" and i + 1 < len(sys.argv) - 1:
            n_trials = int(sys.argv[i + 2])

    print(f"=== PAH4 Bar Size Optuna ===")
    print(f"Study: {STUDY_NAME}")
    print(f"Trials: {n_trials}")
    print(f"Цель: max profit_total при PF >= {MIN_PF}, n >= {MIN_TRADES}")
    print(f"Пространство: min_bar [0–15], max_bar [0–30], шаг {STEP}")
    print()

    storage = optuna.storages.RDBStorage(
        url=DB_PATH,
        engine_kwargs={"connect_args": {"timeout": 30}}
    )

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Уже выполнено trials: {len(completed)}")
    if completed and study.best_value > 0:
        print(f"Текущий лучший: {study.best_value:.2f}%  params={study.best_params}")
    print()

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    print("\n=== РЕЗУЛЬТАТ ===")
    best = study.best_trial
    print(f"Лучший trial #{best.number}")
    print(f"  min_bar_size_pct = {best.params['min_bar_size_pct']:.1f}")
    print(f"  max_bar_size_pct = {best.params['max_bar_size_pct']:.1f}")
    print(f"  Profit = {best.value:.2f}%")
    print(f"  PF     = {best.user_attrs.get('profit_factor', '?')}")
    print(f"  DD     = {best.user_attrs.get('max_drawdown', '?')}%")
    print(f"  SQN    = {best.user_attrs.get('sqn', '?')}")
    print(f"  Trades = {best.user_attrs.get('total_trades', '?')}")
