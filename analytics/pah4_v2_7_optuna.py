#!/usr/bin/env python3
"""
Optuna-оптимизация PriceActionH4_v2_7.

Параметры: atr_period, min_body_atr, max_body_atr,
           min_bar_atr, max_bar_atr, sl_offset_steps.

Цель: максимизировать суммарный профит (profit_total %)
      при ограничении Profit Factor >= 1.5.

use_supertrend и enable_level_filter зафиксированы = "false".

Параллельность: n_jobs=4 — каждый trial создаёт временный файл стратегии
                с уникальным именем класса, запускает docker бэктест.
                Zip-файл результатов читается и сразу удаляется,
                чтобы не засорять BacktestHistory в FreqUI.
"""

import re
import sys
import json
import time
import zipfile
import subprocess
import threading
import optuna
from pathlib import Path

# ── Пути ─────────────────────────────────────────────────────────────────────
STRATEGY_FILE  = Path("/home/dev/trade/user_data/strategies/PriceActionH4_v2_7.py")
STRATEGIES_DIR = Path("/home/dev/trade/user_data/strategies")
CONFIG_FILE    = "/freqtrade/user_data/config_pah4_v2_7.json"
RESULTS_DIR    = Path("/home/dev/trade/user_data/backtest_results")
DB_PATH        = "sqlite:////home/dev/trade/analytics/orb_optuna.db"
STUDY_NAME     = "pah4_v2_7_atr"
TIMERANGE      = "20250101-20260101"

# ── Ограничения ───────────────────────────────────────────────────────────────
MIN_PF     = 1.5    # Profit Factor >= 1.5
MIN_TRADES = 20     # минимум сделок
PENALTY    = 0.0    # возвращаем если ограничения не выполнены

# ── Параллельность ─────────────────────────────────────────────────────────
N_JOBS = 4          # параллельных docker-процессов

# ── Блокировки ─────────────────────────────────────────────────────────────
_print_lock = threading.Lock()   # stdout без перемешивания
_zip_lock   = threading.Lock()   # атомарный find+parse+delete zip


def safe_print(*args, **kwargs) -> None:
    with _print_lock:
        print(*args, **kwargs, flush=True)


# ── Временный файл стратегии ─────────────────────────────────────────────────

def make_temp_strategy(
    trial_number: int,
    atr_period: int,
    min_body_atr: float,
    max_body_atr: float,
    min_bar_atr: float,
    max_bar_atr: float,
    sl_offset_steps: int,
) -> tuple[Path, str]:
    """
    Создаёт временный файл стратегии с уникальным именем класса
    и пропатченными default-значениями параметров.
    Возвращает (путь к файлу, имя класса).
    """
    original = STRATEGY_FILE.read_text()
    class_name = f"PriceActionH4_v2_7_T{trial_number}"
    p = original

    # Переименовываем класс
    p = re.sub(r'class PriceActionH4_v2_7\b', f'class {class_name}', p)

    # Патчим default у atr_period (IntParameter)
    p = re.sub(
        r'(atr_period\s*=\s*IntParameter\([^)]*default=)\d+',
        lambda m: m.group(1) + str(atr_period), p
    )
    # Патчим default у min_body_atr
    p = re.sub(
        r'(min_body_atr\s*=\s*DecimalParameter\([^)]*default=)\d+\.?\d*',
        lambda m: m.group(1) + str(round(min_body_atr, 4)), p
    )
    # Патчим default у max_body_atr
    p = re.sub(
        r'(max_body_atr\s*=\s*DecimalParameter\([^)]*default=)\d+\.?\d*',
        lambda m: m.group(1) + str(round(max_body_atr, 4)), p
    )
    # Патчим default у min_bar_atr
    p = re.sub(
        r'(min_bar_atr\s*=\s*DecimalParameter\([^)]*default=)\d+\.?\d*',
        lambda m: m.group(1) + str(round(min_bar_atr, 4)), p
    )
    # Патчим default у max_bar_atr
    p = re.sub(
        r'(max_bar_atr\s*=\s*DecimalParameter\([^)]*default=)\d+\.?\d*',
        lambda m: m.group(1) + str(round(max_bar_atr, 4)), p
    )
    # Патчим default у sl_offset_steps (IntParameter)
    p = re.sub(
        r'(sl_offset_steps\s*=\s*IntParameter\([^)]*default=)\d+',
        lambda m: m.group(1) + str(sl_offset_steps), p
    )
    # Фиксируем use_supertrend = "false"
    p = re.sub(
        r'(use_supertrend\s*=\s*CategoricalParameter\([^)]*default=")[^"]*(")',
        r'\g<1>false\2', p
    )
    # Фиксируем enable_level_filter = "false"
    p = re.sub(
        r'(enable_level_filter\s*=\s*CategoricalParameter\([^)]*default=")[^"]*(")',
        r'\g<1>false\2', p
    )

    temp_file = STRATEGIES_DIR / f"_pah4_v2_7_trial_{trial_number}.py"
    temp_file.write_text(p)
    return temp_file, class_name


def remove_temp_strategy(temp_file: Path) -> None:
    """Удаляет временный файл стратегии."""
    try:
        temp_file.unlink(missing_ok=True)
    except Exception:
        pass


# ── Запуск бэктеста и парсинг результата ─────────────────────────────────────

def run_backtest(strategy_name: str, trial_number: int) -> dict:
    """
    Запускает docker backtest, парсит zip-результат, УДАЛЯЕТ zip.

    --export trades → zip создаётся в backtest_results
    После чтения zip немедленно удаляется → FreqUI не видит trial-результаты.
    --cache day     → переиспользование рыночных данных между trials.
    -m 2g           → ограничение RAM 2 GB на контейнер.
    """
    # Запоминаем существующие zip-файлы ДО запуска
    existing_zips = set(RESULTS_DIR.glob("backtest-result-*.zip"))

    cmd = [
        "docker", "compose", "run", "--rm",
        "freqtrade",
        "backtesting",
        "--strategy", strategy_name,
        "--config", CONFIG_FILE,
        "--timerange", TIMERANGE,
        "--export", "trades",
        "--cache", "day",
    ]

    result = subprocess.run(
        cmd,
        capture_output=True, text=True,
        cwd="/home/dev/trade"
    )

    if result.returncode != 0:
        safe_print(f"  [T{trial_number}] ОШИБКА docker (code={result.returncode}):\n"
                   f"  {result.stderr[-800:]}")
        return {}

    return _find_parse_delete_zip(existing_zips, strategy_name, trial_number)


def _find_parse_delete_zip(
    existing_zips: set,
    strategy_name: str,
    trial_number: int,
) -> dict:
    """
    Потокобезопасно: находит новый zip для данной стратегии,
    парсит его и СРАЗУ удаляет (чтобы не попал в FreqUI BacktestHistory).
    """
    with _zip_lock:
        all_zips   = set(RESULTS_DIR.glob("backtest-result-*.zip"))
        new_zips   = all_zips - existing_zips

        if not new_zips:
            safe_print(f"  [T{trial_number}] zip не найден")
            return {}

        # Ищем zip который содержит нашу стратегию
        for z in sorted(new_zips, key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with zipfile.ZipFile(z) as zf:
                    names = [n for n in zf.namelist()
                             if n.endswith('.json') and 'meta' not in n]
                    if not names:
                        continue
                    with zf.open(names[0]) as f:
                        data = json.load(f)

                strat_keys = list(data.get('strategy', {}).keys())
                if strategy_name not in strat_keys:
                    continue

                metrics = _extract_metrics(data, strategy_name)
                z.unlink()    # <── удаляем сразу, FreqUI не увидит
                return metrics

            except Exception as e:
                safe_print(f"  [T{trial_number}] ошибка чтения {z.name}: {e}")
                continue

        safe_print(f"  [T{trial_number}] zip для стратегии '{strategy_name}' не найден среди {[z.name for z in new_zips]}")
        return {}


def _extract_metrics(data: dict, strategy_name: str) -> dict:
    """Извлекаем метрики из JSON-структуры freqtrade backtest."""
    r = data['strategy'][strategy_name]
    total = max(r.get('total_trades', 1), 1)
    return {
        'total_trades':  r.get('total_trades', 0),
        'profit_total':  r.get('profit_total', 0.0) * 100,   # в %
        'profit_factor': r.get('profit_factor', 0.0),
        'max_drawdown':  r.get('max_drawdown_account', 0.0) * 100,
        'sharpe':        r.get('sharpe', 0.0),
        'sqn':           r.get('sqn', 0.0),
        'winrate':       r.get('wins', 0) / total * 100,
    }


# ── Целевая функция Optuna ────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    """Целевая функция: максимизировать profit_total% при PF >= 1.5."""

    # ── Пространство поиска ─────────────────────────────────────────────────
    atr_period      = trial.suggest_int  ("atr_period",      14,   60             )
    min_body_atr    = trial.suggest_float("min_body_atr",    0.01, 0.30, step=0.01)
    max_body_atr    = trial.suggest_float("max_body_atr",    0.10, 2.00, step=0.10)
    min_bar_atr     = trial.suggest_float("min_bar_atr",     0.20, 2.00, step=0.10)
    max_bar_atr     = trial.suggest_float("max_bar_atr",     1.00, 6.00, step=0.50)
    sl_offset_steps = trial.suggest_int  ("sl_offset_steps", 2,    10             )

    # ── Логические ограничения ──────────────────────────────────────────────
    if max_body_atr <= min_body_atr:
        return PENALTY
    if max_bar_atr <= min_bar_atr + 0.4:
        return PENALTY

    safe_print(
        f"\n[Trial {trial.number}] "
        f"atr={atr_period}  "
        f"body=[{min_body_atr:.2f},{max_body_atr:.1f}]  "
        f"bar=[{min_bar_atr:.1f},{max_bar_atr:.1f}]  "
        f"sl_steps={sl_offset_steps}"
    )

    # ── Создаём temp-файл стратегии ─────────────────────────────────────────
    temp_file, class_name = make_temp_strategy(
        trial_number    = trial.number,
        atr_period      = atr_period,
        min_body_atr    = min_body_atr,
        max_body_atr    = max_body_atr,
        min_bar_atr     = min_bar_atr,
        max_bar_atr     = max_bar_atr,
        sl_offset_steps = sl_offset_steps,
    )

    try:
        metrics = run_backtest(class_name, trial.number)
    finally:
        remove_temp_strategy(temp_file)

    if not metrics:
        safe_print(f"  [T{trial.number}] → Нет данных")
        return PENALTY

    n      = metrics['total_trades']
    pf     = metrics['profit_factor']
    profit = metrics['profit_total']
    dd     = metrics['max_drawdown']
    sqn    = metrics['sqn']

    safe_print(
        f"  [T{trial.number}] n={n}  PF={pf:.3f}  Profit={profit:.2f}%  "
        f"DD={dd:.2f}%  SQN={sqn:.3f}"
    )

    # Сохраняем доп. атрибуты для дашборда Optuna
    trial.set_user_attr("total_trades",  n)
    trial.set_user_attr("profit_factor", round(pf, 3))
    trial.set_user_attr("max_drawdown",  round(dd, 2))
    trial.set_user_attr("sharpe",        round(metrics['sharpe'], 3))
    trial.set_user_attr("sqn",           round(sqn, 3))
    trial.set_user_attr("winrate",       round(metrics['winrate'], 1))

    # ── Ограничения ──────────────────────────────────────────────────────────
    if n < MIN_TRADES:
        safe_print(f"  [T{trial.number}] ОТКЛОНЁН: мало сделок ({n} < {MIN_TRADES})")
        return PENALTY
    if pf < MIN_PF:
        safe_print(f"  [T{trial.number}] ОТКЛОНЁН: PF={pf:.3f} < {MIN_PF}")
        return PENALTY

    return profit


# ── Точка входа ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    n_trials = 200
    for i, arg in enumerate(sys.argv[1:]):
        if arg == "--trials" and i + 1 < len(sys.argv) - 1:
            n_trials = int(sys.argv[i + 2])

    print("=== PAH4 v2_7 ATR Optuna ===")
    print(f"Study:    {STUDY_NAME}")
    print(f"Trials:   {n_trials}")
    print(f"Цель:     max profit_total% при PF >= {MIN_PF}, trades >= {MIN_TRADES}")
    print(f"Jobs:     {N_JOBS} параллельных")
    print(f"Cache:    day (переиспользование рыночных данных)")
    print(f"Export:   trades + мгновенное удаление zip (FreqUI не увидит)")
    print()

    storage = optuna.storages.RDBStorage(
        url=DB_PATH,
        engine_kwargs={"connect_args": {"timeout": 60}},
    )

    study = optuna.create_study(
        study_name    = STUDY_NAME,
        storage       = storage,
        direction     = "maximize",
        load_if_exists= True,
        sampler       = optuna.samplers.TPESampler(seed=42),
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Уже выполнено trials: {len(completed)}")
    if completed and study.best_value > 0:
        print(f"Текущий лучший: {study.best_value:.2f}%  params={study.best_params}")
    print()

    study.optimize(
        objective,
        n_trials          = n_trials,
        n_jobs            = N_JOBS,
        show_progress_bar = False,
    )

    print("\n=== РЕЗУЛЬТАТ ===")
    best = study.best_trial
    sl_pct = best.params['sl_offset_steps'] * 0.05
    print(f"Лучший trial #{best.number}")
    print(f"  atr_period      = {best.params['atr_period']}")
    print(f"  min_body_atr    = {best.params['min_body_atr']:.2f}")
    print(f"  max_body_atr    = {best.params['max_body_atr']:.1f}")
    print(f"  min_bar_atr     = {best.params['min_bar_atr']:.1f}")
    print(f"  max_bar_atr     = {best.params['max_bar_atr']:.1f}")
    print(f"  sl_offset_steps = {best.params['sl_offset_steps']}  ({sl_pct:.2f}%)")
    print(f"  Profit = {best.value:.2f}%")
    print(f"  PF     = {best.user_attrs.get('profit_factor', '?')}")
    print(f"  DD     = {best.user_attrs.get('max_drawdown', '?')}%")
    print(f"  SQN    = {best.user_attrs.get('sqn', '?')}")
    print(f"  Trades = {best.user_attrs.get('total_trades', '?')}")
    print(f"  WR     = {best.user_attrs.get('winrate', '?')}%")
