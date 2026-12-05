"""
Optuna оптимизация PriceActionComboV1 (4 PA паттерна, H4)
==========================================================
Что оптимизируем (4 параметра):
  - fractal_order         : период rolling max/min уровней (3–15)
  - use_supertrend_exit   : выход по Supertrend после TP (true/false)
  - use_dca               : DCA на 50% отката к стопу (true/false)
  - use_sl_tighten        : подтяжка стопа при попутном сигнале (true/false)

Метрика: Total profit % при условии PF >= 1.0 и trades >= 150
         0.0 если условия не выполнены

Запуск:
  python3 -u analytics/pacombo_v1_optuna.py
  # или через tmux:
  tmux new -s pacombo_optuna
  python3 -u analytics/pacombo_v1_optuna.py
  # Ctrl+B, D — отсоединиться

База данных (общая):
  analytics/orb_optuna.db  — study: pacombo_v1_profit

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
    """Thread-safe print."""
    with _print_lock:
        print(*args, **kwargs, flush=True)

# ── Пути ────────────────────────────────────────────────────────────────────
ROOT        = Path("/home/dev/trade")
USER_DATA   = ROOT / "user_data"
CONFIG_BASE = USER_DATA / "config.json"
DB_PATH     = ROOT / "analytics" / "orb_optuna.db"
STRATEGY_SRC = USER_DATA / "strategies" / "PriceActionComboV1.py"
STUDY_NAME  = "pacombo_v1_profit"
N_JOBS      = 4   # параллельных trials

# ── Пары: все 31 ─────────────────────────────────────────────────────────────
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

# ── Параметры теста ──────────────────────────────────────────────────────────
TIMERANGE         = "20250101-20260101"
STAKE_AMOUNT      = 100
DRY_RUN_WALLET    = 6200         # 31 пары × 200 USDT (1 пара = entry 50 + DCA 50 = 100 × 2 паттерна)
MIN_TRADES        = 150          # минимум сделок (штраф если меньше)
MIN_PROFIT_FACTOR = 1.0          # hard constraint


# ── Патч стратегии (per-trial, изолированные файлы) ─────────────────────────

def _trial_paths(trial_num: int):
    """Уникальные пути для каждого trial — чтобы параллельные не конфликтовали."""
    cls   = f"PAComboV1Trial{trial_num}"
    strat = USER_DATA / "strategies" / f"_pacombo_v1_t{trial_num}_tmp.py"
    cfg   = USER_DATA / f"_pacombo_v1_t{trial_num}_cfg.json"
    return cls, strat, cfg


def patch_strategy(trial_num: int, fractal_order: int,
                   use_supertrend_exit: str, use_dca: str,
                   use_sl_tighten: str) -> tuple:
    """Патчит стратегию в изолированный файл, возвращает (class_name, strat_path, cfg_path)."""
    cls, strat_path, cfg_path = _trial_paths(trial_num)
    src = STRATEGY_SRC.read_text()

    patches = [
        (r"(fractal_order\s*=\s*IntParameter\([^)]*?default=)\d+",
         rf"\g<1>{fractal_order}"),
        (r'(use_supertrend_exit\s*=\s*CategoricalParameter\([^)]*?,\s*default=)"[^"]*"',
         rf'\g<1>"{use_supertrend_exit}"'),
        (r'(use_dca\s*=\s*CategoricalParameter\([^)]*?,\s*default=)"[^"]*"',
         rf'\g<1>"{use_dca}"'),
        (r'(use_sl_tighten\s*=\s*CategoricalParameter\([^)]*?,\s*default=)"[^"]*"',
         rf'\g<1>"{use_sl_tighten}"'),
    ]
    patched = src
    for pattern, replacement in patches:
        patched = re.sub(pattern, replacement, patched)
    patched = patched.replace("class PriceActionComboV1(", f"class {cls}(")
    strat_path.write_text(patched)

    with open(CONFIG_BASE) as f:
        cfg = json.load(f)
    cfg["exchange"]["pair_whitelist"] = PAIRS
    cfg["max_open_trades"]            = -1
    cfg["position_stacking"]          = True
    cfg["stake_amount"]               = STAKE_AMOUNT
    cfg["dry_run_wallet"]             = DRY_RUN_WALLET
    cfg["stoploss"]                   = -0.10
    cfg["use_custom_stoploss"]        = True
    cfg_path.write_text(json.dumps(cfg, indent=2))

    return cls, strat_path, cfg_path


# ── Парсинг метрик ────────────────────────────────────────────────────────────

def _parse_metric(text: str, label: str, default: float = 0.0) -> float:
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
      1. Предлагаем 4 параметра
      2. Патчим стратегию + конфиг
      3. Запускаем backtest через Docker
      4. Парсим метрики
      5. Возвращаем Total profit % (или 0.0 при нарушении constraints)
    """
    fractal_order       = trial.suggest_int("fractal_order", 3, 15)
    use_supertrend_exit = trial.suggest_categorical("use_supertrend_exit", ["true", "false"])
    use_dca             = trial.suggest_categorical("use_dca",             ["true", "false"])
    use_sl_tighten      = trial.suggest_categorical("use_sl_tighten",      ["true", "false"])

    cls, strat_path, cfg_path = patch_strategy(
        trial.number, fractal_order, use_supertrend_exit, use_dca, use_sl_tighten
    )
    # Путь конфига внутри контейнера (user_data/ → /freqtrade/user_data/)
    cfg_container = f"/freqtrade/user_data/{cfg_path.name}"

    try:
        result = subprocess.run(
            [
                "docker", "compose",
                "-f", str(ROOT / "docker-compose.yml"),
                "run", "--rm", "freqtrade",
                "backtesting",
                "--config",   cfg_container,
                "--strategy", cls,
                "--timerange", TIMERANGE,
                "--export",   "none",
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

    marker = "★" if (score > 0 and _is_new_best(trial, score)) else " "
    tprint(
        f"{marker} #{trial.number:04d} | "
        f"frac={fractal_order:2d} "
        f"st={use_supertrend_exit[0]} "
        f"dca={use_dca[0]} "
        f"sl_t={use_sl_tighten[0]} "
        f"→ PF={profit_factor:.2f} P={total_profit:+.2f}% "
        f"Sort={sortino:.2f} DD={max_drawdown:.1f}% n={num_trades:.0f} "
        f"| {reason} score={score:.2f}"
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
    try:
        if study.best_trial.number == trial.number and study.best_value > 0:
            p = study.best_params
            print(
                f"\n{'='*70}\n"
                f"★  НОВЫЙ РЕКОРД  Trial #{trial.number} | score={study.best_value:.2f}%\n"
                f"   fractal_order       = {p.get('fractal_order')}\n"
                f"   use_supertrend_exit = {p.get('use_supertrend_exit')}\n"
                f"   use_dca             = {p.get('use_dca')}\n"
                f"   use_sl_tighten      = {p.get('use_sl_tighten')}\n"
                f"{'='*70}\n"
            )
    except ValueError:
        pass


# ── Dashboard ─────────────────────────────────────────────────────────────────

def ensure_dashboard() -> None:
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
            [dashboard_bin, f"sqlite:///{DB_PATH}", "--host", "0.0.0.0", "--port", "8095"],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    time.sleep(2)
    print("  Дашборд запущен → http://77.73.232.19:8095/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  PriceActionComboV1 — Optuna оптимизация")
    print("=" * 70)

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
    print(f"\n  Study:      {STUDY_NAME}")
    print(f"  DB:         {DB_PATH}")
    print(f"  Пары:       {len(PAIRS)}")
    print(f"  Период:     {TIMERANGE}")
    print(f"  Метрика:    Total profit % (если PF >= {MIN_PROFIT_FACTOR} и trades >= {MIN_TRADES})")
    print(f"  Параметры:  fractal_order, use_supertrend_exit, use_dca, use_sl_tighten")
    print(f"  Готово:     {already_done} trials")
    print(f"  Стоп:       Ctrl+C — прогресс сохранён в SQLite\n")
    print("-" * 70)
    print("  # trial | frac st dca sl_t → PF    Profit    Sort  DD    n  | score")
    print("-" * 70)

    try:
        study.optimize(
            run_backtest,
            n_trials=None,
            n_jobs=N_JOBS,
            show_progress_bar=False,
            callbacks=[_log_best],
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\n\nОстановлено пользователем.")

    completed = [t for t in study.trials if t.state.name == "COMPLETE" and t.value > 0]
    print(f"\n{'='*70}")
    print(f"ЗАВЕРШЕНО: {len(study.trials)} trials, прибыльных: {len(completed)}")

    if completed:
        best = study.best_trial
        print(f"\nЛУЧШИЙ РЕЗУЛЬТАТ: Trial #{best.number}  score={study.best_value:.2f}%")
        print("ПАРАМЕТРЫ:")
        for k, v in best.params.items():
            print(f"  {k:25s} = {v}")
        print(f"\nСмотри дашборд: http://77.73.232.19:8095/")
    else:
        print("Прибыльных trials не найдено. Попробуй больше итераций.")


if __name__ == "__main__":
    main()
