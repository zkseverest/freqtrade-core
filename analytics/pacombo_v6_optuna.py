"""
Optuna оптимизация PriceActionComboV6_2
========================================
Что оптимизируем (7 параметров):
  - use_level_1d        : уровни max/min за 1 день (True/False)
  - use_level_1w        : уровни max/min за 1 неделю (True/False)
  - level_zone_width    : ширина зоны уровня в ATR (0.2–2.0)
  - obs_close_min_pct   : мин. закрытие OBS от экстремума в % (0.0–5.0)
  - obs_close_max_pct   : макс. закрытие OBS от экстремума в % (1.0–10.0)
  - h4_filter_mode      : block_opposite | require_same
  - use_supertrend_exit : SuperTrend выход после TP (True/False)

Метрика: Total profit % при условии PF >= 1.0 и trades >= 100
         0.0 если условия не выполнены

Запуск:
  python3 -u analytics/pacombo_v6_optuna.py

  # Или через tmux (рекомендуется):
  tmux new -s pacombo_v6
  python3 -u analytics/pacombo_v6_optuna.py
  # Ctrl+B, D — отсоединиться

База данных: analytics/orb_optuna.db  — study: pacombo_v6_profit

Дашборд:
  http://77.73.232.19:8095/
"""

import json
import re
import subprocess
import threading
import time
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

optuna.logging.set_verbosity(optuna.logging.WARNING)

_print_lock = threading.Lock()


def tprint(*args, **kwargs):
    """Thread-safe вывод."""
    with _print_lock:
        print(*args, **kwargs, flush=True)


# ── Пути ─────────────────────────────────────────────────────────────────────
ROOT         = Path("/home/dev/trade")
USER_DATA    = ROOT / "user_data"
CONFIG_BASE  = USER_DATA / "config_v6_run.json"   # конфиг с 31 парой, wallet=6000
STRATEGY_SRC = USER_DATA / "strategies" / "PriceActionComboV6_2.py"
DB_PATH      = ROOT / "analytics" / "orb_optuna.db"
STUDY_NAME   = "pacombo_v6_profit"
N_JOBS       = 4   # параллельных trials

# ── Пары: 31 пара ─────────────────────────────────────────────────────────────
PAIRS = [
    "BTC/USDT:USDT",      "ETH/USDT:USDT",       "BNB/USDT:USDT",
    "XRP/USDT:USDT",      "DOGE/USDT:USDT",       "AAVE/USDT:USDT",
    "SOL/USDT:USDT",      "ADA/USDT:USDT",        "1000SHIB/USDT:USDT",
    "IOTA/USDT:USDT",     "NEAR/USDT:USDT",       "ZEC/USDT:USDT",
    "FIL/USDT:USDT",      "TON/USDT:USDT",        "SUI/USDT:USDT",
    "QTUM/USDT:USDT",     "SUSHI/USDT:USDT",      "HBAR/USDT:USDT",
    "1INCH/USDT:USDT",    "AVAX/USDT:USDT",       "EGLD/USDT:USDT",
    "BAND/USDT:USDT",     "ATOM/USDT:USDT",       "BCH/USDT:USDT",
    "XMR/USDT:USDT",      "LINK/USDT:USDT",       "TAO/USDT:USDT",
    "ARPA/USDT:USDT",     "LTC/USDT:USDT",        "OP/USDT:USDT",
    "DOT/USDT:USDT",
]

# ── Параметры теста ───────────────────────────────────────────────────────────
TIMERANGE         = "20250101-20260101"
STAKE_AMOUNT      = 100
DRY_RUN_WALLET    = 6000
MIN_TRADES        = 100    # H4 фильтр сокращает сделки; минимум снижен
MIN_PROFIT_FACTOR = 1.0    # hard constraint


# ── Патч стратегии ────────────────────────────────────────────────────────────

def _trial_paths(trial_num: int):
    """Уникальные пути для каждого trial (параллельная изоляция)."""
    cls   = f"PAComboV6Trial{trial_num}"
    strat = USER_DATA / "strategies" / f"_pacombo_v6_t{trial_num}_tmp.py"
    cfg   = USER_DATA / f"_pacombo_v6_t{trial_num}_cfg.json"
    return cls, strat, cfg


def patch_strategy(
    trial_num: int,
    use_level_1d: bool,
    use_level_1w: bool,
    level_zone_width: float,
    obs_close_min_pct: float,
    obs_close_max_pct: float,
    h4_filter_mode: str,
    use_supertrend_exit: bool,
) -> tuple:
    """
    Патчит стратегию в изолированный файл.
    Возвращает (class_name, strat_path, cfg_path).
    """
    cls, strat_path, cfg_path = _trial_paths(trial_num)
    src = STRATEGY_SRC.read_text()

    # Патчим BooleanParameter(default=...) — меняем default
    patches = [
        # BooleanParameter
        (r'(use_level_1d\s*=\s*BooleanParameter\(default=)(?:True|False)',
         rf'\g<1>{use_level_1d}'),
        (r'(use_level_1w\s*=\s*BooleanParameter\(default=)(?:True|False)',
         rf'\g<1>{use_level_1w}'),
        (r'(use_supertrend_exit\s*=\s*BooleanParameter\(default=)(?:True|False)',
         rf'\g<1>{use_supertrend_exit}'),
        # DecimalParameter — меняем default
        (r'(level_zone_width\s*=\s*DecimalParameter\([^)]*?,\s*default=)[\d.]+',
         rf'\g<1>{level_zone_width:.1f}'),
        (r'(obs_close_min_pct\s*=\s*DecimalParameter\([^)]*?,\s*default=)[\d.]+',
         rf'\g<1>{obs_close_min_pct:.1f}'),
        (r'(obs_close_max_pct\s*=\s*DecimalParameter\([^)]*?,\s*default=)[\d.]+',
         rf'\g<1>{obs_close_max_pct:.1f}'),
        # CategoricalParameter
        (r'(h4_filter_mode\s*=\s*CategoricalParameter\([^)]*?,\s*default=)"[^"]*"',
         rf'\g<1>"{h4_filter_mode}"'),
    ]

    patched = src
    for pattern, replacement in patches:
        patched = re.sub(pattern, replacement, patched)

    # Переименовываем класс чтобы избежать конфликтов при параллельных trials
    patched = patched.replace("class PriceActionComboV6_2(", f"class {cls}(")
    strat_path.write_text(patched)

    # Создаём конфиг с нужными парами и параметрами
    with open(CONFIG_BASE) as f:
        cfg = json.load(f)
    cfg["exchange"]["pair_whitelist"] = PAIRS
    cfg["max_open_trades"]            = -1         # без ограничения
    cfg["position_stacking"]          = True
    cfg["stake_amount"]               = STAKE_AMOUNT
    cfg["dry_run_wallet"]             = DRY_RUN_WALLET
    cfg["stoploss"]                   = -0.10
    cfg["use_custom_stoploss"]        = True
    cfg_path.write_text(json.dumps(cfg, indent=2))

    return cls, strat_path, cfg_path


# ── Парсинг метрик ────────────────────────────────────────────────────────────

def _parse_metric(text: str, label: str, default: float = 0.0) -> float:
    """Ищет первое число в строке, содержащей label (case-insensitive)."""
    for line in text.splitlines():
        if label.lower() in line.lower():
            numbers = re.findall(r"[-+]?\d*\.?\d+", line)
            if numbers:
                try:
                    return float(numbers[0])
                except ValueError:
                    pass
    return default


# ── Objective ─────────────────────────────────────────────────────────────────

def run_backtest(trial: optuna.Trial) -> float:
    """
    Один trial:
      1. Предлагаем 7 параметров
      2. Патчим стратегию + конфиг
      3. Запускаем backtest через Docker
      4. Парсим метрики
      5. Возвращаем Total profit % (или 0.0 при нарушении constraints)
    """
    use_level_1d        = trial.suggest_categorical("use_level_1d",        [True, False])
    use_level_1w        = trial.suggest_categorical("use_level_1w",        [True, False])
    level_zone_width    = trial.suggest_float("level_zone_width",    0.2, 2.0, step=0.1)
    obs_close_min_pct   = trial.suggest_float("obs_close_min_pct",   0.0, 4.0, step=0.5)
    obs_close_max_pct   = trial.suggest_float("obs_close_max_pct",   2.0, 10.0, step=0.5)
    h4_filter_mode      = trial.suggest_categorical("h4_filter_mode",      ["block_opposite", "require_same"])
    use_supertrend_exit = trial.suggest_categorical("use_supertrend_exit", [True, False])

    # Constraint: obs_close_max > obs_close_min + 1.0
    if obs_close_max_pct <= obs_close_min_pct + 1.0:
        return 0.0

    cls, strat_path, cfg_path = patch_strategy(
        trial.number,
        use_level_1d,
        use_level_1w,
        level_zone_width,
        obs_close_min_pct,
        obs_close_max_pct,
        h4_filter_mode,
        use_supertrend_exit,
    )
    cfg_container = f"/freqtrade/user_data/{cfg_path.name}"

    try:
        result = subprocess.run(
            [
                "docker", "compose",
                "-f", str(ROOT / "docker-compose.yml"),
                "run", "--rm", "freqtrade",
                "backtesting",
                "--config",    cfg_container,
                "--strategy",  cls,
                "--timerange", TIMERANGE,
                "--export",    "none",
                "--cache",     "none",
            ],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        tprint(f"  Trial #{trial.number:04d} | TIMEOUT")
        strat_path.unlink(missing_ok=True)
        cfg_path.unlink(missing_ok=True)
        return 0.0
    finally:
        strat_path.unlink(missing_ok=True)
        cfg_path.unlink(missing_ok=True)

    output = result.stdout + result.stderr

    profit_factor = _parse_metric(output, "Profit factor",          default=0.0)
    total_profit  = _parse_metric(output, "Total profit %",         default=-999.0)
    num_trades    = _parse_metric(output, "Total/Daily Avg Trades", default=0.0)
    sortino       = _parse_metric(output, "Sortino",                default=0.0)
    max_drawdown  = _parse_metric(output, "Max Drawdown",           default=100.0)

    # Hard constraints
    if num_trades < MIN_TRADES:
        score  = 0.0
        reason = f"мало сделок ({num_trades:.0f}<{MIN_TRADES})"
    elif profit_factor < MIN_PROFIT_FACTOR:
        score  = 0.0
        reason = f"PF={profit_factor:.2f}<{MIN_PROFIT_FACTOR}"
    else:
        score  = total_profit
        reason = "OK"

    # Компактный лог каждого trial
    marker = "★" if (score > 0 and _is_new_best(trial, score)) else " "
    tprint(
        f"{marker} #{trial.number:04d} | "
        f"1d={str(use_level_1d)[0]} "
        f"1w={str(use_level_1w)[0]} "
        f"zw={level_zone_width:.1f} "
        f"mn={obs_close_min_pct:.1f} "
        f"mx={obs_close_max_pct:.1f} "
        f"h4={h4_filter_mode[:4]} "
        f"st={str(use_supertrend_exit)[0]} "
        f"→ PF={profit_factor:.2f} P={total_profit:+.2f}% "
        f"Sort={sortino:.2f} DD={max_drawdown:.1f}% n={num_trades:.0f} "
        f"| {reason}"
    )

    return score


_best_score: float = -1e9


def _is_new_best(trial: optuna.Trial, score: float) -> bool:
    global _best_score
    if score > _best_score:
        _best_score = score
        return True
    return False


def _log_best(study: optuna.Study, trial: optuna.Trial) -> None:
    """Выводит сообщение при новом рекорде."""
    try:
        if study.best_trial.number == trial.number and study.best_value > 0:
            p = study.best_params
            tprint(
                f"\n{'='*72}\n"
                f"★  НОВЫЙ РЕКОРД  Trial #{trial.number} | score={study.best_value:.2f}%\n"
                f"   use_level_1d        = {p.get('use_level_1d')}\n"
                f"   use_level_1w        = {p.get('use_level_1w')}\n"
                f"   level_zone_width    = {p.get('level_zone_width')}\n"
                f"   obs_close_min_pct   = {p.get('obs_close_min_pct')}\n"
                f"   obs_close_max_pct   = {p.get('obs_close_max_pct')}\n"
                f"   h4_filter_mode      = {p.get('h4_filter_mode')}\n"
                f"   use_supertrend_exit = {p.get('use_supertrend_exit')}\n"
                f"{'='*72}\n"
            )
    except ValueError:
        pass


# ── Dashboard ─────────────────────────────────────────────────────────────────

def ensure_dashboard() -> None:
    """Запускает Optuna Dashboard если ещё не запущен."""
    import shutil
    check = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True)
    if "8095" in check.stdout:
        print("  Дашборд уже запущен → http://77.73.232.19:8095/")
        return

    dashboard_bin = (
        shutil.which("optuna-dashboard")
        or "/home/dev/.local/bin/optuna-dashboard"
    )
    log_file = ROOT / "analytics" / "optuna_dashboard.log"
    with open(log_file, "a") as lf:
        subprocess.Popen(
            [dashboard_bin, f"sqlite:///{DB_PATH}",
             "--host", "0.0.0.0", "--port", "8095"],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    time.sleep(2)
    print("  Дашборд запущен → http://77.73.232.19:8095/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 72)
    print("  PriceActionComboV6_2 — Optuna оптимизация (7 параметров)")
    print("=" * 72)

    ensure_dashboard()

    storage = f"sqlite:///{DB_PATH}"
    sampler = TPESampler(seed=42, n_startup_trials=20)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    already_done = len(study.trials)

    # ── Warm start: добавляем заведомо хорошие параметры если study новый ─────
    # Базовый: V6_1 (PF=1.03, +11 USDT) без SuperTrend
    # Тест ST:  то же + use_supertrend_exit=True
    # Широкий:  block_opposite + оба уровня + tight zone
    WARM_START = [
        {"use_level_1d": True,  "use_level_1w": True,  "level_zone_width": 0.5,
         "obs_close_min_pct": 1.5, "obs_close_max_pct": 7.0,
         "h4_filter_mode": "require_same", "use_supertrend_exit": False},
        {"use_level_1d": True,  "use_level_1w": True,  "level_zone_width": 0.5,
         "obs_close_min_pct": 1.5, "obs_close_max_pct": 7.0,
         "h4_filter_mode": "require_same", "use_supertrend_exit": True},
        {"use_level_1d": True,  "use_level_1w": True,  "level_zone_width": 0.5,
         "obs_close_min_pct": 2.0, "obs_close_max_pct": 8.0,
         "h4_filter_mode": "require_same", "use_supertrend_exit": True},
        {"use_level_1d": True,  "use_level_1w": True,  "level_zone_width": 0.7,
         "obs_close_min_pct": 1.5, "obs_close_max_pct": 7.0,
         "h4_filter_mode": "require_same", "use_supertrend_exit": True},
        {"use_level_1d": True,  "use_level_1w": False, "level_zone_width": 0.5,
         "obs_close_min_pct": 1.5, "obs_close_max_pct": 7.0,
         "h4_filter_mode": "require_same", "use_supertrend_exit": True},
        {"use_level_1d": False, "use_level_1w": True,  "level_zone_width": 0.5,
         "obs_close_min_pct": 1.5, "obs_close_max_pct": 7.0,
         "h4_filter_mode": "require_same", "use_supertrend_exit": True},
    ]
    enqueued = 0
    existing_params = [t.params for t in study.trials]
    for ws in WARM_START:
        if ws not in existing_params:
            study.enqueue_trial(ws)
            enqueued += 1
    if enqueued:
        print(f"  Warm-start: добавлено {enqueued} trials в очередь")
    print(f"\n  Study:      {STUDY_NAME}")
    print(f"  DB:         {DB_PATH}")
    print(f"  Стратегия:  PriceActionComboV6_2")
    print(f"  Конфиг:     {CONFIG_BASE.name}  ({len(PAIRS)} пар)")
    print(f"  Период:     {TIMERANGE}")
    print(f"  Метрика:    Total profit % (если PF >= {MIN_PROFIT_FACTOR} и trades >= {MIN_TRADES})")
    print(f"  Параметры:  use_level_1d, use_level_1w, level_zone_width,")
    print(f"              obs_close_min_pct, obs_close_max_pct,")
    print(f"              h4_filter_mode, use_supertrend_exit")
    print(f"  Готово:     {already_done} trials")
    print(f"  Потоков:    {N_JOBS}")
    print(f"  Стоп:       Ctrl+C — прогресс сохранён в SQLite\n")
    print("-" * 72)
    print("  # trial | 1d 1w zw  mn  mx  h4   st → PF   Profit  Sort DD  n | score")
    print("-" * 72)

    try:
        study.optimize(
            run_backtest,
            n_trials=None,          # бесконечно, до Ctrl+C
            n_jobs=N_JOBS,
            show_progress_bar=False,
            callbacks=[_log_best],
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\n\nОстановлено пользователем.")

    completed = [t for t in study.trials if t.state.name == "COMPLETE" and (t.value or 0) > 0]
    print(f"\n{'='*72}")
    print(f"ЗАВЕРШЕНО: {len(study.trials)} trials, прибыльных: {len(completed)}")

    if completed:
        best = study.best_trial
        print(f"\nЛУЧШИЙ РЕЗУЛЬТАТ: Trial #{best.number}  score={study.best_value:.2f}%")
        print("ПАРАМЕТРЫ:")
        for k, v in best.params.items():
            print(f"  {k:25s} = {v}")
        print(f"\nДашборд: http://77.73.232.19:8095/")
    else:
        print("Прибыльных trials не найдено. Попробуй больше итераций.")


if __name__ == "__main__":
    main()
